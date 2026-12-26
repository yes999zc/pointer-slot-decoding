<div align="center">

# Pointer-Slot Decoding (PSD)

### *Open-Source Engineering Technical Report: Single-KV Tool Routing, Constrained Argument Decoding, and Packed 4-Bit Edge Inference*

**[English](README.md) · [简体中文](README_zh.md)**

<p>
  <a href="https://psd.bakeyzhang.dev"><img src="https://img.shields.io/badge/Project_Page-psd.bakeyzhang.dev-0F766E.svg?logo=githubpages&logoColor=white" alt="Project Page"></a>
  <a href="https://doi.org/10.5281/zenodo.25436807"><img src="https://zenodo.org/badge/github/1503899180.svg" alt="Zenodo DOI"></a>
  <a href="https://github.com/yes999zc/pointer-slot-decoding/releases/download/v1.3.1/tech_report_en.pdf"><img src="https://img.shields.io/badge/Tech_Report_PDF-v1.3.1-0072B2.svg?logo=adobeacrobatreader&logoColor=white" alt="Technical Report PDF v1.3.1"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-2563EB.svg" alt="Apache-2.0 License"></a>
</p>

<p>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB.svg?logo=python&logoColor=white" alt="Python 3.11+"></a>
  <a href="#mlx-edge-runtime"><img src="https://img.shields.io/badge/Pure_MLX_4--Bit-169.15_MiB-0F766E.svg" alt="Pure MLX 4-Bit 169.15 MiB"></a>
  <a href="#quickstart"><img src="https://img.shields.io/badge/Pytest-143_Passed-16A34A.svg?logo=pytest&logoColor=white" alt="Pytest 143 Passed"></a>
  <a href="https://huggingface.co/Bask2021/pointer-slot-decoding-0.3b-mcp-mlx-4bit"><img src="https://img.shields.io/badge/HF_MLX_4--Bit-Live-16A34A.svg?logo=huggingface&logoColor=white" alt="Hugging Face MLX 4-Bit"></a>
  <a href="https://www.modelscope.ai/models/CONG_ZHANG/pointer-slot-decoding-0.3b-mcp"><img src="https://img.shields.io/badge/ModelScope-Prototype_Weights-0F766E.svg" alt="ModelScope Prototype Weights"></a>
</p>

**[Project Page](https://psd.bakeyzhang.dev) · [Tech Report EN (`v1.3.1`)](https://github.com/yes999zc/pointer-slot-decoding/releases/download/v1.3.1/tech_report_en.pdf) · [中文技术报告 (`v1.3.1`)](https://github.com/yes999zc/pointer-slot-decoding/releases/download/v1.3.1/tech_report_zh.pdf) · [Release `v1.3.1`](https://github.com/yes999zc/pointer-slot-decoding/releases/tag/v1.3.1) · [Legacy `v1.2.4`](https://github.com/yes999zc/pointer-slot-decoding/releases/tag/v1.2.4) · [MLX 4-Bit Runtime](#mlx-edge-runtime) · [BFCL v4 Postmortem](#bfcl-postmortem) · [Decision Guide](#decision-guide) · [Quickstart](#quickstart)**

<br/>

<img src="docs/assets/psd_how_it_works_en.png" alt="How Pointer-Slot Decoding (PSD) Works: 4 Blocks, 1 Cache" width="96%"/>

</div>

> **Project Status & Positioning (`v1.3.1` Technical Report):**
> This repository is an **open-source engineering prototype and technical report**, *not* an academic journal paper, theoretical claim, or SOTA leaderboard claim. PSD combines three existing mechanisms inside one shared KV cache (hidden-state routing/probing + bilinear pointer selection + prefix-forced grammar-constrained decoding). **Superseded `v1.2.4` notice:** earlier `v1.2.4` headline numbers (including `97.17%` synthetic MCP and `60.08%` 5-subset BFCL) are retired from main claims due to post-audit benchmark shortcuts (see Section 5 & Appendix A). Starting with `v1.3`, this repository documents:
> 1. The working single-KV implementation and zero-PyTorch packed 4-bit Apple MLX runtime (`169.15 MiB` bundle);
> 2. Real same-hardware Apple M2 Ultra 4-bit bandwidth measurements (`~5–6` saved-token break-even);
> 3. An honest clean-room BFCL v4 postmortem (official 8-subset data under a custom tool-disjoint split, not comparable with the official leaderboard) documenting four concrete engineering failure modes;
> 4. Full disclosure and archival relegation of legacy `v1.2.x` synthetic MCP/GUI/5-subset runs.

---

<a id="news"></a>
## Release Notes

- **`2026-12-27` · Release `v1.3.1` (Postmortem Metric & Naming Precision Patch):** Clarified that the clean-room BFCL v4 evaluation uses a custom connected-component tool-disjoint split (not directly comparable with the official leaderboard); replaced raw negative `valid_nll_score` with positive mean validation loss and disclosed the AR (LM-only) vs. PSD (S1+S2 joint) loss asymmetry; added positive false-abstain rate (`n=350`) and abstention F1 alongside abstention recall; renamed Single-KV vs. batched agreement to parity rate with exact native (`100.0%` BF16) vs. `K=32` breakdown; fixed Chinese `subrun` wording and added explicit `v1.2.4` retired-headline notice. See also the [Chinese Engineering Guide (`v1.3.1`)](paper/zh/Pointer-Slot-Decoding_中文工程技术报告精读_v1.3.1.md).
- **`2026-12-27` · Release `v1.3.0` (Engineering Technical Report Edition):** Reframed the entire project, website (`psd.bakeyzhang.dev`), EN/ZH PDFs (`tech_report_en.pdf`, `tech_report_zh.pdf`), and `CITATION.cff` (`type: report`) as an open-source engineering technical report and postmortem; corrected `MNN-Pocket-0.3B` unique tied parameter count (`302.831M` = `0.303B`); demoted legacy `v1.2.x` synthetic MCP/GUI/5-subset tables into an explicitly caveated archive appendix. Legacy tag [`v1.2.4`](https://github.com/yes999zc/pointer-slot-decoding/releases/tag/v1.2.4) remains immutable for citation traceability.
- **`2026-12-22` · Pure-MLX Packed 4-Bit Runtime & Weights:** Published zero-PyTorch packed 4-bit MLX runtime ([`mlx_runtime.py`](src/ptrslot/backends/mlx_runtime.py), [`export_mlx_4bit.py`](scripts/export_mlx_4bit.py), [`demo_mlx_4bit.py`](examples/demo_mlx_4bit.py), [`EDGE_MLX_BENCH_REPORT.md`](docs/EDGE_MLX_BENCH_REPORT.md)) and M2 Ultra same-hardware `AR+GBNF` vs. `PSD` bandwidth benchmarks (`169.15 MiB` bundle, `402.9–428.4 MiB` RSS, `~5–6` saved-token break-even).

---

<a id="architecture"></a>
## 1. Architecture Overview (`src/ptrslot/`)

<p align="center">
  <img src="docs/assets/fig1_architecture.png" alt="Pointer-Slot Decoding (PSD) Single-Backbone, Single-KV Architecture" width="96%"/>
</p>

PSD runs a single unmodified causal LM (`MNN-Pocket-0.3B` [`302.831M` tied params] or `Qwen3-4B`) with zero custom 2D attention masks and zero vocabulary expansion:
- **Stage 1A (Catalog Prefix + Labeled Sentinels):** Caches the static tool catalog prefix (`#0..#(K-1)`) with bit-identical warm KV reuse, appends escaped user text and labeled option sentinels `<|box_start|>#i id label<|box_end|>`, and scores slots with a compact FP32 unit-RMSNorm bilinear pointer head (`2.04 MB` at `0.3B`; `5.90 MB` at `4B`).
- **Stage 1B (Boundary-Margin Routing):** A compact FP32 cascade MLP uses pointer statistics and the multi-slot boundary margin (`Δ_bnd = min(H) - max(M)`) to decide `exec` vs. `abstain`/`escalate`, exiting with 0 decoded tokens on abstention.
- **Stage 2 (Single-KV Prefix Handoff + Constrained Arguments):** On `exec`, the runtime pins selected slot prefixes directly into the shared KV cache and decodes short grammar-constrained argument spans (structural `0.00%` out-of-catalog IDs by construction).

---

<a id="mlx-edge-runtime"></a>
## 2. Packed 4-Bit Pure-MLX Runtime & Real M2 Ultra Bandwidth Break-Even

Simulated BF16 fake quantization on datacenter GPUs hides edge memory-bandwidth realities. All measurements below were collected on an **Apple M2 Ultra (`64 GB` unified memory, `800 GB/s`, zero PyTorch: `sys.modules["torch"] = None`)** using interleaved per-sample execution over the exact same packed 4-bit `model.safetensors` ([`EDGE_MLX_BENCH_REPORT.md`](docs/EDGE_MLX_BENCH_REPORT.md), [`mlx_m2ultra_ar_vs_psd_latency.json`](experiments/phase14_mlx/mlx_m2ultra_ar_vs_psd_latency.json)).

### Bundle Footprint & Local Parity (`real_int4_mlx`, Zero PyTorch)
- **Core package:** **`169.15 MiB`** (`162.60 MiB` packed `uint32` group-64 affine 4-bit weights [`3.55×` smaller than BF16] + `1.95 MiB` exact FP32 heads + `4.60 MiB` tokenizer/metadata).
- **Runtime footprint:** `379.9–440.6 ms` cold load; `402.9 MiB` RSS / `415.7 MiB` Metal (demo) and `428.4 MiB` RSS / `1,166.6 MiB` Metal (full `N=600` eval with KV snapshots).
- **Local parity (`N=64` vs. PyTorch MPS simulated W4A16):** `98.44%` Route, `98.44%` Tool-ID, `96.88%` E2E parsed-call agreement.

### Same-Hardware M2 Ultra 4-Bit Control: `AR+GBNF` vs. `PSD` (Warm KV, `K=32`)

| Slice (`K=32`, M2 Ultra 4-Bit MLX) | N | `AR+GBNF` E2E p50 | `PSD` E2E p50 (matched / live) | Saved Tokens | `PSD` vs. `AR` (`p50`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Abstain (3-tok `ABSTAIN` vs. 0-tok exit)** | 32 | **30.46 ms** | 39.49 ms / 41.24 ms | `3.00` | `0.77×` / `0.74×` *(AR faster)* |
| **Escalate (4-tok vs. 0-tok exit)** | 12 | **34.54 ms** | 39.13 ms / 41.36 ms | `4.00` | `0.88×` / `0.84×` *(AR faster)* |
| **Exec (Single-Tool)** | 24 | 109.32 ms | 111.12 ms / **95.40 ms** | `5.21` | `0.98×` / `1.15×` *(break-even)* |
| **Overall Natural Mix (`65/25/10`)** | 32 | 94.99 ms | 96.84 ms / **84.96 ms** | `5.78` | `0.98×` / `1.12×` *(break-even)* |
| **Exec (Parallel 2-Tool)** | 16 | 243.48 ms | **221.54 ms** / **223.95 ms** | **`12.38`** | **`1.10×`** / **`1.09×`** *(PSD faster)* |

**Key Bandwidth Takeaway:** PSD reduces Stage-2 decode time on every slice (`58.83 ms` vs. `81.81 ms` on natural traffic) and cuts grammar-mask time roughly in half (`2.42 ms` vs. `6.70 ms`), **but** its `~361`-token `entity_first` sentinel suffix adds `+24.8 ms` to warm Stage-1 prefill versus AR's `~45`-token suffix. On an `800 GB/s` bus decoding 0.3B 4-bit at `~4.5 ms/token`, true break-even is **~5–6 saved tokens**. Eager HuggingFace PyTorch GPU speedups (`3×+`) largely reflect Python per-step dispatch overhead (`~55.4 ms/tok`), not real packed 4-bit hardware speedups.

---

<a id="bfcl-postmortem"></a>
## 3. Clean-Room BFCL v4 Postmortem (Official 8-Subset Data, Custom Tool-Disjoint Split)

To test PSD without synthetic shortcuts, we evaluated data from **all 8 official BFCL v4 subsets** (`simple`, `live_simple`, `multiple`, `live_multiple`, `parallel`, `parallel_multiple`, `irrelevance`, `live_irrelevance`) repartitioned into a **custom connected-component tool-disjoint split** (`train=2,404`, `valid=516`, `test=515`: `350` positive + `165` abstention; non-modifying length-matched slice `n=328`; **not directly comparable with official BFCL leaderboard scores**), with symmetric `tie_eps=1e-6` and compiled `xgrammar==0.2.9` on an NVIDIA A100-SXM4-80GB (`MNN-Pocket-0.3B`, `302.831M` tied params, `seed=42`). The sweep halted when subrun #4 (`AR+GBNF W4A16 PTQ` at `K=32`) triggered an evaluator crash; the three completed subruns below each finished all 8 subsets.

| Metric (`MNN-Pocket-0.3B`, `seed=42`, A100-80GB) | `AR+GBNF (BF16)` | `PSD (BF16)` | `PSD (W4A16 PTQ)` |
| :--- | :---: | :---: | :---: |
| Step-50 `mean_loss` / `grad_norm` | `1.5627` / **`1.92`** | `4.1435` / `90.01` | *(0-epoch PTQ)* |
| Mean validation loss *(lower is better; not cross-arm comparable)* | `0.0851` *(LM-only)* | `0.7226` *(S1+S2)* | `0.8234` *(S1+S2)* |
| Native 8-subset overall AST (`N=515`) | **`54.0%`** | `48.0%` | `45.4%` |
| Native positive AST (`n=350`) / Stage-1 Tool Exact | **`41.1%`** / **`75.1%`** | `28.6%` / `66.6%` | `23.1%` / `53.4%` |
| Conditional Stage-2 Arg-EM (given exact tool) | **`54.8%`** (`144/263`) | `42.9%` (`100/233`) | `N/A` |
| Native abstention recall (`n=165` abstention subset) | `81.2%` (`134/165`) | **`89.1%`** (`147/165`) | **`92.7%`** (`153/165`) |
| Positive false-abstain rate (`n=350`) / Abstention F1 | **`15.7%`** / `75.7%` | `20.6%` / **`76.6%`** | `28.9%` / `73.0%` |
| Length-matched custom slice (`n=328`) | **`64.3%`** | `59.1%` | `57.9%` |
| Zero-shot `K=32` positive AST / Stage-1 Tool Exact (`n=350`) | **`11.7%`** / **`20.3%`** | `0.3%` / `2.3%` | `0.3%` / `2.0%` |
| Eager PyTorch native p50 wall time / mean tokens | `1,065.8 ms` / `38.7` | **`336.7 ms` (`3.17×`)** / **`23.6`** | **`277.9 ms`** / **`20.6`** |
| Single-KV (`bs=1`) vs. batched parity rate (`N=64`: 32 nat / 32 K32) | `93.75%` (`100%`/`87.5%`) | `95.31%` (`100%`/`90.6%`) | `92.19%` (`90.6%`/`93.8%`) |

*(Note: Raw logs store `valid_nll_score = -mean_loss` for checkpoint maximization; because AR measures LM-only loss while PSD sums S1+S2 loss, use Conditional Stage-2 Arg-EM for direct Stage-2 comparison. For parity rate, both BF16 arms match `32/32 = 100.0%` on native prompts; the 4.7–7.8% combined drift reflects BF16 left-padded batched GEMM/SDPA floating-point reduction order flipping borderline greedy argmax tokens.)*

### Four Reproducible Engineering Lessons
1. **Joint Head–LoRA Gradient Starvation (`grad_norm=90.01` vs. `1.92`):** Feeding unnormalized `last_hidden_state` directly into `route_proj`/`query_proj`/`slot_proj` (`LayerNorm` placed *after* linear projections) spiked total gradient norm to `90.01`. Shared `clip_grad_norm_(1.0)` crushed Stage-2 LoRA updates by `~90×`, directly dropping conditional Stage-2 Arg-EM by `-11.9 pp` (`42.9%` vs. `54.8%`) even when Stage 1 picked the right tool. **Fix:** Pre-projection `RMSNorm` + decoupled head/LoRA gradient clipping (or frozen backbone during Stage 1) + hard step-50 `grad_norm` abort gate.
2. **Zero-Shot `K=32` Collapse Under 0.3B Representation Anisotropy:** A 128-dim pointer head trained only on `K=1..6` collapsed to `2.3%` Stage-1 exactness on 6k-token `K=32` prompts (below `1/32 = 3.1%` chance; native exactness already dropped from `79.2%` at `K=2` to `30.3%` at `K=5`). On base `MNN-Pocket-0.3B`, final-layer entity off-diagonal cosine reaches `0.937` (dropping to `0.243` with centering). **Fix:** Use external BM25/bi-encoder retrieval to prune large catalogs, or train symmetrically with multi-distractor catalogs and centered mid-layer features.
3. **Eager PyTorch vs. Packed 4-Bit Bandwidth Distortion:** Eager PyTorch's `3.17×` speedup overstates real edge gains (Section 2).
4. **4-Bit GBNF Arbitrary-Precision Integer Overflow:** Under 4-bit PTQ + JSON Schema `type: "integer"`, the quantized model generated a valid JSON integer exceeding 309 decimal digits, crashing `math.isfinite(float(pred))` with `OverflowError`. **Fix:** Guard `math.isfinite` strictly to `float` instances and fuzz-test AST evaluators with 400-digit integers before any cloud sweep.

---

<a id="decision-guide"></a>
## 4. Engineering Decision Guide (When NOT to Use PSD)

| Scenario | Recommended Default | Why |
| :--- | :--- | :--- |
| Small catalogs (`K <= 6`), nested JSON args, general chat | **Standard `AR+GBNF` (XGrammar)** (+ small LoRA if needed) | Pointer overhead offers little disambiguation gain; compact slot syntax fights pretrained JSON priors. |
| Large catalogs (`K >= 16–32`) without large-`K` head training | **External BM25 / bi-encoder retriever** → pruned catalog + `AR+GBNF` | Short-catalog pointer heads collapse zero-shot at `K=32`; pruning distractors also cleans Stage-2 KV. |
| Fast 0-token abstention on high-bandwidth 4-bit edge GPUs | **Step-0 calibrated `AR+GBNF` early exit** (`P("[]"\|prompt) > tau`) | Avoids PSD's `+24.8 ms` sentinel suffix (`30.46 ms` vs. `39.49 ms` on M2 Ultra). |
| Closed vertical catalog needing structural 0% OOC IDs & parallel header savings | **PSD** (with pre-projection `RMSNorm`, decoupled clipping, external policy layer) | Structural `0.00%` out-of-catalog IDs, strong abstention, `1.10×` 4-bit MLX speedup at `>= 6–12` saved tokens. |

---

<a id="legacy-archive"></a>
## 5. Legacy `v1.2.x` Historical Archive & Post-Audit Disclosure

<details>
<summary><strong>Click to expand Post-Audit Disclosure & Archived <code>v1.2.4</code> Runs (NOT Academic SOTA Claims)</strong></summary>

<br/>

Post-release integrity audits identified four methodological flaws in the legacy `v1.1.0–v1.2.4` benchmark scripts:
1. Legacy `bfcl_mcp.py` & `gui_control.py` contained `99.44%–100%` blind catalog shortcuts (solvable by a 20-line regex).
2. Legacy 5-subset `bfcl_official.py` omitted `simple` and `live_simple`, creating a `99.16%` blind `K=1` + length abstention shortcut.
3. Legacy `ar_qat.py` used `tie_eps=0.005` against PSD's `1e-6`.
4. Legacy `BalancedJsonValueGrammar` checked balanced braces rather than full JSON-Schema typing (unlike compiled `xgrammar==0.2.9`).

All legacy JSON logs (`experiments/`) and deterministic generator outputs (`paper/tables/*.tex`, `paper/figures/*.pdf`) are preserved unchanged strictly for historical traceability and `generate_paper_assets.py --verify` reproducibility—see Appendix A–C of [`tech_report_en.pdf`](https://github.com/yes999zc/pointer-slot-decoding/releases/download/v1.3.1/tech_report_en.pdf) and the immutable [`v1.2.4`](https://github.com/yes999zc/pointer-slot-decoding/releases/tag/v1.2.4) release tag.

</details>

---

<a id="model-zoo"></a>
## 6. Open-Source Prototype Weights

All prototype binaries are hosted on Hugging Face and ModelScope (not in Git); runnable examples live in [`examples/`](examples/):

| Artifact | Backbone & Footprint | Status & Scope Warning | Links |
| :--- | :--- | :--- | :--- |
| **PSD-0.3B-MCP** *(Apache-2.0)* | `MNN-Pocket-0.3B` (`302.831M` tied params) + `2.04 MB` FP32 heads | **Templated-English prototype only** (`2,400` synthetic prompts; `0.6%` default exec coverage on public `BFCL v3 live` without domain retraining) | [Hugging Face](https://huggingface.co/Bask2021/pointer-slot-decoding-0.3b-mcp) · [ModelScope](https://www.modelscope.ai/models/CONG_ZHANG/pointer-slot-decoding-0.3b-mcp) · [`demo_mcp_03b.py`](examples/demo_mcp_03b.py) |
| **PSD-0.3B-MCP Pure-MLX 4-Bit** *(Apache-2.0)* | Packed `uint32` `162.60 MiB` + `1.95 MiB` FP32 heads (`169.15 MiB` total) | **Zero-PyTorch Apple Silicon MLX reference bundle** (`402.9–428.4 MiB` RSS; same synthetic domain limits as above) | [Hugging Face](https://huggingface.co/Bask2021/pointer-slot-decoding-0.3b-mcp-mlx-4bit) · [ModelScope](https://www.modelscope.ai/models/CONG_ZHANG/pointer-slot-decoding-0.3b-mcp-mlx-4bit) · [`demo_mlx_4bit.py`](examples/demo_mlx_4bit.py) |

---

<a id="quickstart"></a>
## 7. Quickstart & Verification

```bash
git clone https://github.com/yes999zc/pointer-slot-decoding.git
cd pointer-slot-decoding
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,paper]"

# Run standalone zero-PyTorch packed 4-bit MLX demo (Apple Silicon)
huggingface-cli download Bask2021/pointer-slot-decoding-0.3b-mcp-mlx-4bit --local-dir ./psd-0.3b-mcp-mlx4
python3 examples/demo_mlx_4bit.py --model-dir ./psd-0.3b-mcp-mlx4

# Verify unit tests, lint, archived assets, and repository hygiene on CPU
env -u PYTHONPATH pytest
env -u PYTHONPATH ruff check src tests scripts experiments/scripts examples
env -u PYTHONPATH python3 experiments/scripts/generate_paper_assets.py --verify
env -u PYTHONPATH python3 scripts/check_repo_hygiene.py
```

---

<a id="citation"></a>
## Citation & License

```bibtex
@techreport{zhang2026pointer,
  title         = {Pointer-Slot Decoding (PSD): An Engineering Technical Report on Single-KV Tool Routing, Constrained Argument Decoding, and Packed 4-Bit Edge Inference},
  author        = {Zhang, Cong},
  institution   = {Independent Researcher},
  year          = {2026},
  month         = dec,
  number        = {v1.3.1},
  doi           = {10.5281/zenodo.25436807},
  url           = {https://doi.org/10.5281/zenodo.25436807},
  note          = {Open-Source Engineering Technical Report & Postmortem. Code: https://github.com/yes999zc/pointer-slot-decoding | Project Page: https://psd.bakeyzhang.dev}
}
```

- **Author:** CONG ZHANG · Independent Researcher · `bakeyzhang.dev` · `zhangcong1985@gmail.com` · [`CITATION.cff`](CITATION.cff)
- **License:** [Apache License 2.0](LICENSE)
- **Privacy Boundary:** No private household datasets, no real entity IDs, and no raw user utterances, verified by [`scripts/check_repo_hygiene.py`](scripts/check_repo_hygiene.py).

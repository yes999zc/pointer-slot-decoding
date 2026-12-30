<div align="center">

# Pointer-Slot Decoding (PSD) 2.0

### *Scalable Static-KV Routing, Conformal Pruning, and Zero-Padding 4-Bit Edge Quantization*

**[English](README.md) · [简体中文](README_zh.md)**

<p>
  <a href="https://psd.bakeyzhang.dev"><img src="https://img.shields.io/badge/Project_Page-psd.bakeyzhang.dev-1E40AF.svg?logo=githubpages&logoColor=white" alt="Project Page"></a>
  <a href="https://github.com/yes999zc/pointer-slot-decoding/actions/workflows/verify-psd2.yml"><img src="https://github.com/yes999zc/pointer-slot-decoding/actions/workflows/verify-psd2.yml/badge.svg" alt="Verify PSD 2.0"></a>
  <a href="https://doi.org/10.5281/zenodo.25436807"><img src="https://zenodo.org/badge/github/1503899180.svg" alt="Zenodo DOI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-0A6B63.svg" alt="Apache-2.0 License"></a>
</p>

<p>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB.svg?logo=python&logoColor=white" alt="Python 3.11+"></a>
  <a href="verification_v2/README.md"><img src="https://img.shields.io/badge/Core_Verification-3_Pillars_Verified-16A34A.svg" alt="Core Verification"></a>
  <a href="docs/EDGE_MLX_BENCH_REPORT.md"><img src="https://img.shields.io/badge/Pure_MLX_4--Bit-169.15_MiB-1E40AF.svg" alt="Pure MLX 4-Bit 169.15 MiB"></a>
  <a href="https://psd.bakeyzhang.dev/v1.3.1.html"><img src="https://img.shields.io/badge/Archive-v1.3.1-B45309.svg" alt="v1.3.1 Archive"></a>
</p>

**[Project Page (`psd.bakeyzhang.dev`)](https://psd.bakeyzhang.dev) · [EN PDF (`v2.0.1`)](https://github.com/yes999zc/pointer-slot-decoding/releases/latest/download/psd2_tech_report_en.pdf) · [中文 PDF (`v2.0.1`)](https://github.com/yes999zc/pointer-slot-decoding/releases/latest/download/psd2_tech_report_zh.pdf) · [Core Suite (`verification_v2/`)](verification_v2/README.md) · [Research Hub (`bakeyzhang.dev`)](https://bakeyzhang.dev)**

<br/>

<img src="docs/assets/psd2_how_it_works_en.svg" alt="How Pointer-Slot Decoding (PSD) 2.0 Works: One Quantized Backbone, One Reusable Block KV Cache, and Three Static-KV Mechanisms" width="98%"/>

</div>

> **Scope (`v2.0.1`):**
> Pointer-Slot Decoding (PSD) replaces autoregressive tool-ID generation and repetitive schema prefills with lightweight FP32 pointer readout over a single shared static KV cache. This repository hosts the focused **PSD 2.0 Technical Report**, the **3-pillar pure-CPU mathematical verification suite (`verification_v2/`)**, the **zero-PyTorch packed 4-bit Apple MLX runtime (`src/ptrslot/backends/mlx_runtime.py`)**, and the project site ([psd.bakeyzhang.dev](https://psd.bakeyzhang.dev)). Real-hardware Apple M2 Ultra MLX measurements (`docs/EDGE_MLX_BENCH_REPORT.md`) and pure-CPU 5-seed theoretical verification (`verification_v2/`) are reported strictly separately.

---

## 1. Before vs. After & Core Static-KV Architecture

<div align="center">
  <img src="docs/assets/psd2_before_after_en.svg" alt="Naive Baselines vs PSD 2.0 Static-KV Core Mechanisms" width="98%"/>
  <br/><br/>
  <img src="docs/assets/psd2_architecture.svg" alt="Pointer-Slot Decoding (PSD) 2.0 Core Static-KV Inference Architecture" width="98%"/>
</div>

---

## 2. Three Core Static-KV Verification Pillars

All three base mechanisms below are verified across 5 independent seeds (`42..46`) with pure-CPU NumPy/SciPy/SymPy scripts, frozen JSON artifacts, explicit refutation counterexamples, and automated SHA-256 + AST parity checks (`verification_v2/run_all_audits.py`):

| Core Pillar | Directory | Key Pure-CPU Verified Metric | Refuted Baseline | Operating Scope |
| :--- | :--- | :--- | :--- | :--- |
| **Dynamic Block KV, Unified RoPE & Online Ridge Whitening** | [`dynamic_block_kv/`](verification_v2/dynamic_block_kv/) | Unified RoPE `91.15%` ($N=500, \rho=0.96$); $\lambda^*=0.004359$ `85.61%`; Sherman-Morrison `62.26 µs` (`2.42×`, `0/15,000` cond violations); Gray-Zone Two-Hop `-87.93%` KV (`0.81%` vs `0.78%` flat err) | Naive RoPE `35.10%`; Causal prefix `43.40%`; Unreg `1.65%`; Top-1 floor `21.76%` | Whitening gains (`+14.75` to `+51.80 pp`) arise on unnormalized keys ($\sigma_u > 0$) |
| **Extended-Real `Mondrian-k` Conformal Pruning & 3-State Escalation** | [`conformal_pruning/`](verification_v2/conformal_pruning/) | `99.26%` coverage (`99.31%` at $k=6$) in `4.89` mean slots (`99.02%` compression, `10.86×` tighter than RAG); 3-state Pareto `38.5×` lower cloud cost (`0.273` vs `10.531`), `0.47%` sel FE, `95.90%` OOV-ASK F1 | Naive per-slot `57.60%` ($k=8, \alpha=0.05$); Single-vector RAG `53.15` slots | Exclude OOV queries from in-domain conformal calibration split |
| **Zero-Padding Paley-Kronecker 4-Bit Hadamard PTQ & BF16 Bound** | [`quantized_capacity/`](verification_v2/quantized_capacity/) | `0%`-pad $H_{28}\otimes H_{32}$ ($d=896$) & $H_{20}\otimes H_{128}$ ($d=2560$), max IP err `3.997e-15`; $\alpha=2.0$ outlier rescue `100.00%`; $d=896$ 3-bit cliff `100.0%`; FP32 log-space `0.00%` underflow (`+5.04` opt bits @ `0.54%` mem) | Raw 4-bit `1.33%`; Raw 3-bit `24.0%`; BF16 $2^{-9}$ tail underflow `51.61%` | Fuse orthogonal $Q$ offline into adjacent linear projections before weight packing |

---

## 3. Preserved Real-Hardware Edge Runtime & Companion Proxy

- **Standalone Pure-MLX Packed 4-Bit Runtime (`src/ptrslot/backends/mlx_runtime.py`):** `169.15 MiB` total disk bundle, zero PyTorch dependency (`402.9–428.4 MiB` RSS on Apple M2 Ultra), `96.88%` W4A16 parity, and `~5–6` saved-token break-even (`1.09×–1.10×` on parallel 2-tool calls vs `0.77×` on 3-token abstention). Full hardware measurements in [`docs/EDGE_MLX_BENCH_REPORT.md`](docs/EDGE_MLX_BENCH_REPORT.md).
- **Companion Zero-Training MCP Proxy (`mcp-sifter`):** Need immediate drop-in ridge whitening and conformal pruning in front of unmodified MCP servers without model fine-tuning? Maintained independently at **[mcpsifter.bakeyzhang.dev](https://mcpsifter.bakeyzhang.dev)** and **[`yes999zc/mcp-sifter`](https://github.com/yes999zc/mcp-sifter)** (DOI [`10.5281/zenodo.25775704`](https://doi.org/10.5281/zenodo.25775704)).
- **Historical Archive (`v1.3.1` / `v1.2.4`):** Preserved at **[`psd.bakeyzhang.dev/v1.3.1.html`](https://psd.bakeyzhang.dev/v1.3.1.html)** and source tags [`v1.3.1`](https://github.com/yes999zc/pointer-slot-decoding/tree/v1.3.1) / [`v1.2.4`](https://github.com/yes999zc/pointer-slot-decoding/tree/v1.2.4).

---

## 4. Quick Verification (Pure CPU)

```bash
# 1. Verify SHA-256 digests, AST purity, all 3 core theorem suites, and website/report parity
#    (pure Python standard library, < 2 s)
python3 verification_v2/run_all_audits.py

# 2. Verify repository hygiene (size caps, forbidden extensions, zero credential/private leaks)
python3 scripts/check_repo_hygiene.py

# 3. Optional: install package and run unit tests
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,paper]"
pytest
```

---

## Citation, Contributing & License

```bibtex
@techreport{zhang2026psd2,
  title         = {Pointer-Slot Decoding (PSD) 2.0: Scalable Static-KV Routing, Conformal Pruning, and Zero-Padding 4-Bit Edge Quantization},
  author        = {Zhang, Cong},
  institution   = {Independent Researcher},
  year          = {2026},
  month         = dec,
  number        = {v2.0.1},
  doi           = {10.5281/zenodo.25436807},
  url           = {https://doi.org/10.5281/zenodo.25436807},
  note          = {Open-Source Technical Report & Static-KV Core Verification Suite. Code: https://github.com/yes999zc/pointer-slot-decoding | Project Page: https://psd.bakeyzhang.dev}
}
```

- **Author:** Cong Zhang · Independent Researcher · [bakeyzhang.dev](https://bakeyzhang.dev) · [psd.bakeyzhang.dev](https://psd.bakeyzhang.dev) · [github.com/yes999zc](https://github.com/yes999zc) · [`CITATION.cff`](CITATION.cff)
- **Contributing & Security:** [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`SECURITY.md`](SECURITY.md) · [GitHub Discussions](https://github.com/yes999zc/pointer-slot-decoding/discussions) · [Issues](https://github.com/yes999zc/pointer-slot-decoding/issues)
- **License:** [Apache License 2.0](LICENSE)

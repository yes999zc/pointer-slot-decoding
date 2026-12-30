<div align="center">

# Pointer-Slot Decoding (PSD) 2.0

### *Multi-Slot Static-KV Routing, Edge Compression, and Deterministic Guard Architectures*

**[English](README.md) · [简体中文](README_zh.md)**

<p>
  <a href="https://psd.bakeyzhang.dev"><img src="https://img.shields.io/badge/Project_Page-psd.bakeyzhang.dev-1E40AF.svg?logo=githubpages&logoColor=white" alt="Project Page"></a>
  <a href="https://github.com/yes999zc/pointer-slot-decoding/actions/workflows/verify-psd2.yml"><img src="https://github.com/yes999zc/pointer-slot-decoding/actions/workflows/verify-psd2.yml/badge.svg" alt="Verify PSD 2.0"></a>
  <a href="https://doi.org/10.5281/zenodo.25436807"><img src="https://zenodo.org/badge/github/1503899180.svg" alt="Zenodo DOI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-0A6B63.svg" alt="Apache-2.0 License"></a>
</p>

<p>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB.svg?logo=python&logoColor=white" alt="Python 3.11+"></a>
  <a href="verification_v2/README.md"><img src="https://img.shields.io/badge/Verification_Suite-M1--M9_Verified-16A34A.svg" alt="M1-M9 Verified"></a>
  <a href="docs/EDGE_MLX_BENCH_REPORT.md"><img src="https://img.shields.io/badge/Pure_MLX_4--Bit-169.15_MiB-1E40AF.svg" alt="Pure MLX 4-Bit 169.15 MiB"></a>
  <a href="https://psd.bakeyzhang.dev/v1.3.1.html"><img src="https://img.shields.io/badge/Archive-v1.3.1-B45309.svg" alt="v1.3.1 Archive"></a>
</p>

**[Project Page (`psd.bakeyzhang.dev`)](https://psd.bakeyzhang.dev) · [EN PDF (`v2.0.0`)](https://github.com/yes999zc/pointer-slot-decoding/releases/latest/download/psd2_tech_report_en.pdf) · [中文 PDF (`v2.0.0`)](https://github.com/yes999zc/pointer-slot-decoding/releases/latest/download/psd2_tech_report_zh.pdf) · [9-Module Suite (`verification_v2/`)](verification_v2/README.md) · [Research Hub (`bakeyzhang.dev`)](https://bakeyzhang.dev)**

<br/>

<img src="docs/assets/psd2_how_it_works_en.svg" alt="How Pointer-Slot Decoding (PSD) 2.0 Works: Single Static-KV Cache Across Four Layers" width="98%"/>

</div>

> **Scope (`v2.0.0`):**
> This repository hosts the **PSD 2.0 Technical Report**, the **9-module pure-CPU mathematical and matrix verification suite (`verification_v2/`, `M1–M9`)**, the **zero-PyTorch packed 4-bit Apple MLX runtime (`src/ptrslot/backends/mlx_runtime.py`)**, and the project site ([psd.bakeyzhang.dev](https://psd.bakeyzhang.dev)). Real-hardware Apple M2 Ultra MLX measurements (`docs/EDGE_MLX_BENCH_REPORT.md`) and pure-CPU 5-seed theoretical verification (`verification_v2/`) are reported separately.

---

## 1. Before vs. After & Four-Layer Architecture

<div align="center">
  <img src="docs/assets/psd2_before_after_en.svg" alt="PSD 2.0 Before vs After: Single Static-KV Architecture Comparison" width="98%"/>
  <br/><br/>
  <img src="docs/assets/psd2_architecture.svg" alt="Pointer-Slot Decoding (PSD) 2.0 Four-Layer Multi-Slot Static-KV Architecture" width="98%"/>
</div>

---

## 2. Nine-Module Verification Matrix (`M1–M9`)

All nine modules below are verified across 5 independent seeds (`42..46`) with pure-CPU NumPy/SciPy/SymPy scripts, frozen JSON artifacts, explicit failure counterexamples, and automated SHA-256 + AST parity checks (`verification_v2/run_all_audits.py`):

| Layer | Module | Core Mechanism | Key Pure-CPU Metric | Scope & Assumptions |
| :--- | :--- | :--- | :--- | :--- |
| **Layer 1** | **M1** (`track_a`) | Dynamic Block KV, Unified RoPE & Online Ridge Whitening | `85.61%` vs `1.65%` unreg ($\lambda^*$); `62.26 µs` hot-swap (`2.42×`); Gray-Zone Two-Hop `-87.93%` KV | Whitening gain requires unnormalized keys ($\sigma_u > 0$) |
| **Layer 1** | **M2** (`track_b`) | `Mondrian-k` Conformal Pruning & 3-State Pareto Routing | `99.26%` cov in `4.89` tools (`10.86×` smaller than RAG); `38.5×` cheaper than 500-tool cloud | Exclude OOV from in-domain calibration split |
| **Layer 2** | **M3** (`track_c`) | `0%`-Padding Paley-Kronecker Hadamard 4-Bit PTQ & BF16 Bound | Outlier rescue `1.33% -> 100.00%`; `0.00%` FP32 log-space underflow vs `51.61%` BF16 | Fuse orthogonal $Q$ into adjacent layers before packing |
| **Layer 2** | **M4** (`track_d`) | Zero-SGD Sparse MoE Submodular Carving & Hybrid Water-Filling | `97.19%` EM at `10%` experts vs `25.91%` Weight×Norm (`+71.28 pp`); `79.01×` Lazy Greedy speedup | High open-vocab KL; pair with white-box slot cards |
| **Layer 3** | **M5** (`track_1`) | Hybrid $\mathbb{R}^C \times (S^1)^C$ Manifold Binding & `PSGuard-v2` | `90.53%` EM (4,500 blind eps); `-94.23%` clone FP; `91.07%` vs `34.27%` midnight-wrap Case-B | Free-form text stays on Stage-2 short decoding |
| **Layer 3** | **M6** (`track_2`) | Cross-Turn Atomic Provenance Register, Rank-16 & `DAG-Guard` | `99.60%` 8-turn EM (`0 B` KV growth); `400/400` exact DP optimum; `0.00%` cycles; Zipf LRU `1.4469 -> 0.5050` | Symmetric cycle ties ($\Delta_{\mathrm{FAS}}<0.25$) escalate |
| **Layer 3** | **M7** (`track_e`) | Exact Minimal 2D/3D Spatial Kernel ($r^*=6/8$) & `Spatial-Guard` | `97.50%` 2-hop 2nd-ordinal DOM; `0.343 ms` 2D & `0.270 ms` 3D guards (`0.00%` violations) | Requires structured DOM / SE(3) bounding geometry |
| **Layer 4** | **M8** (`track_f`) | ASR Dual-Channel Fusion & `PIRC-1..4` Zero-MI Firewall | `w*_phon=0.4322`; `0.00%` white-box PGD hijack vs `99.90%` leaky mask; `0.0000` bits MI | Multi-turn isolation requires block-provenance mask |
| **Layer 4** | **M9** (`track_g`) | Dynamic ReAct `Field-Delta Keying`, POMDP & `Loop-Guard` | `1,227.9×` SNR on real JSON; `-63.86%` episode cost vs cloud; `0.00%` timeouts & false kills | Window $W$ requires $O(1)$ Brent anchor for $L > W$ |

---

## 3. Preserved Real-Hardware Edge Runtime & v1.3.1 Archive

- **Standalone Pure-MLX Packed 4-Bit Runtime (`src/ptrslot/backends/mlx_runtime.py`):** `169.15 MiB` total disk bundle, zero PyTorch dependency (`402.9–428.4 MiB` RSS on Apple M2 Ultra), establishing the `~5–6` saved-token break-even (`1.09×–1.10×` on parallel 2-tool calls vs `0.74×–0.77×` on 3-token abstention). Full measurements in [`docs/EDGE_MLX_BENCH_REPORT.md`](docs/EDGE_MLX_BENCH_REPORT.md).
- **Companion Zero-Training MCP Proxy (`mcp-sifter`):** For a standalone drop-in proxy that applies M1–M2 and M8–M9 principles to black-box Model Context Protocol endpoints without fine-tuning, see **[mcpsifter.bakeyzhang.dev](https://mcpsifter.bakeyzhang.dev)** and **[`yes999zc/mcp-sifter`](https://github.com/yes999zc/mcp-sifter)**.
- **Historical Archive (`v1.3.1` / `v1.2.4`):** Preserved at **[`psd.bakeyzhang.dev/v1.3.1.html`](https://psd.bakeyzhang.dev/v1.3.1.html)** and source tags [`v1.3.1`](https://github.com/yes999zc/pointer-slot-decoding/tree/v1.3.1) / [`v1.2.4`](https://github.com/yes999zc/pointer-slot-decoding/tree/v1.2.4).

---

## 4. Quick Verification (Pure CPU)

```bash
# 1. Verify all 9 modules' SHA-256 digests, AST purity, frozen JSON theorems, and website/report parity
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
  title         = {Pointer-Slot Decoding (PSD) 2.0: Multi-Slot Static-KV Routing, Edge Compression, and Deterministic Guard Architectures},
  author        = {Zhang, Cong},
  institution   = {Independent Researcher},
  year          = {2026},
  month         = dec,
  number        = {v2.0.0},
  doi           = {10.5281/zenodo.25436807},
  url           = {https://doi.org/10.5281/zenodo.25436807},
  note          = {Open-Source Technical Report & 9-Module Verification Suite. Code: https://github.com/yes999zc/pointer-slot-decoding | Project Page: https://psd.bakeyzhang.dev}
}
```

- **Author:** Cong Zhang · Independent Researcher · [bakeyzhang.dev](https://bakeyzhang.dev) · [psd.bakeyzhang.dev](https://psd.bakeyzhang.dev) · [github.com/yes999zc](https://github.com/yes999zc) · [`CITATION.cff`](CITATION.cff)
- **Contributing & Security:** [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`SECURITY.md`](SECURITY.md) · [GitHub Discussions](https://github.com/yes999zc/pointer-slot-decoding/discussions) · [Issues](https://github.com/yes999zc/pointer-slot-decoding/issues)
- **License:** [Apache License 2.0](LICENSE)

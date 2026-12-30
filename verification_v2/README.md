# PSD 2.0 — Core Static-KV Pure-CPU Verification Suite (`verification_v2/`)

This directory contains the self-contained pure-CPU mathematical and matrix verification suite backing the **Pointer-Slot Decoding (PSD) 2.0 Technical Report** and [psd.bakeyzhang.dev](https://psd.bakeyzhang.dev).

## Evidence Separation

- **Pure-CPU theoretical & matrix verification (`verification_v2/`)**: Closed-form algebraic bounds, explicit counterexamples, and 5-seed (`42..46`) NumPy/SciPy/SymPy experiments covering the three core mechanisms of the PSD static-KV base (zero GPU, PyTorch, MLX, or regex-routing dependencies).
- **Real-hardware edge baseline**: Preserved separately in `docs/EDGE_MLX_BENCH_REPORT.md` and `src/ptrslot/backends/mlx_runtime.py` (Apple M2 Ultra packed 4-bit MLX runtime, `169.15 MiB` disk bundle).
- **Companion black-box MCP proxy**: The standalone zero-training MCP gateway (`mcp-sifter`) lives in its own repository ([`yes999zc/mcp-sifter`](https://github.com/yes999zc/mcp-sifter) · [mcpsifter.bakeyzhang.dev](https://mcpsifter.bakeyzhang.dev) · DOI [`10.5281/zenodo.25775704`](https://doi.org/10.5281/zenodo.25775704)).

## Core Verification Suites

| Directory | Mechanism | Key Verified Results | Frozen JSON |
| :--- | :--- | :--- | :--- |
| `dynamic_block_kv/` | Dynamic Block KV, Unified RoPE Alignment & Online Ridge Whitening | Unified RoPE `91.15%` vs. `35.10%` naive ($N=500$); optimal $\lambda^*$ `85.61%` vs. `1.65%` unreg; `62.26 µs` Sherman-Morrison hot-swap (`2.42×`); Gray-Zone Two-Hop `-87.93%` KV | `results_dynamic_block_kv.json` |
| `conformal_pruning/` | Set-Inclusion `Mondrian-k` Conformal Pruning & Three-State Escalation | `99.26%` coverage in `4.89` mean slots (`10.86×` smaller than single-vector RAG); `0.47%` selective FE risk; `0.39%` OOV cloud leak; `38.5×` lower expected cost than 500-tool cloud | `results_conformal_pruning.json` |
| `quantized_capacity/` | Zero-Padding Paley-Kronecker Hadamard 4-Bit PTQ & BF16 Precision Bounds | `0%`-padding $H_{28}\otimes H_{32}$ ($d=896$) & $H_{20}\otimes H_{128}$ ($d=2560$); outlier rescue `1.33% -> 100.00%`; 3-bit cliff `24.0% -> 100.0%`; FP32 log-space `0.00%` vs. `51.61%` BF16 underflow | `results_quantized_capacity.json` |

## One-Command Verification

```bash
python3 verification_v2/run_all_audits.py
```

Checks performed:
1. **SHA-256 manifest verification** against `verification_v2/SHA256SUMS.txt` (6 entries).
2. **AST and runtime purity audit** across all 3 pure-CPU scripts (valid syntax, zero GPU/PyTorch/MLX/regex imports).
3. **Core static-KV frozen-JSON invariant gate** verifying every headline bound, violation count (`0`), and 5-seed aggregate.
4. **Website & LaTeX parity audit** confirming `docs/data/psd2_core_metrics.json`, `paper_v2/tables/generated_v2_macros.tex`, `docs/index.html`, READMEs, and report sources stay synced with zero drift.

# PSD 2.0 — 9-Module Pure-CPU Verification Suite (`verification_v2/`)

This directory contains the self-contained pure-CPU mathematical and matrix verification suite (`M1–M9`) backing the **Pointer-Slot Decoding (PSD) 2.0 Technical Report** and [psd.bakeyzhang.dev](https://psd.bakeyzhang.dev).

## Scope

- **Pure-CPU theoretical & matrix verification (`verification_v2/`)**: Closed-form algebraic bounds, explicit counterexamples, SymPy symbolic identities, finite-difference gradient checks, and 5-seed (`42..46`) NumPy/SciPy/SymPy experiments (zero GPU, PyTorch, MLX, or regex-routing dependencies).
- **Real-hardware baseline**: Preserved separately in `docs/EDGE_MLX_BENCH_REPORT.md` and `experiments/phase14_mlx/` (Apple M2 Ultra packed 4-bit MLX runtime, `169.15 MiB` disk bundle).
- **Companion black-box MCP proxy**: The standalone zero-training MCP gateway (`mcp-sifter`) lives in its own repository ([`yes999zc/mcp-sifter`](https://github.com/yes999zc/mcp-sifter) · [mcpsifter.bakeyzhang.dev](https://mcpsifter.bakeyzhang.dev)) with its own empirical benchmark suite and technical report.

## Module Inventory (`M1–M9`)

| Module | Directory | Core Mechanism & Verified Results | Frozen JSON(s) |
| :--- | :--- | :--- | :--- |
| **M1** | `track_a_dynamic_block_kv/` | Dynamic Block KV, Unified RoPE Alignment, Online Ridge Whitening ($\lambda^*$, $T=1000$ hot-swaps), Gray-Zone Two-Hop (`-87.93%` KV) | `results_dynamic_block_kv.json` |
| **M2** | `track_b_conformal_pruning/` | Set-Inclusion `Mondrian-k` Conformal Pruning (`99.26%` coverage, `10.86×` smaller than RAG), Three-State Lagrangian Pareto Routing | `results_conformal_pruning.json` |
| **M3** | `track_c_quantized_capacity/` | `0%`-Padding Paley-Kronecker Hadamard 4-Bit Quantization (`1.33% -> 100.00%` outlier rescue), Exact BF16 $2^{-9}$ Tail Underflow | `results_quantized_capacity.json` |
| **M4** | `track_d_moe_carving/` | Zero-SGD Sparse MoE Submodular Log-Det Carving + Hybrid Attention Water-Filling (`97.19%` EM at `10%` experts vs. `25.91%` Weight×Norm) | `results_moe_carving.json` |
| **M5** | `track_1_hybrid_args/` | High-Dim Hybrid Discrete × Continuous × Circular Manifold Binding + Routing-Coupled Geodesic `PSGuard-v2` (`90.53%` EM, `-94.23%` clone FP) | `results_hybrid_arg.json`, `results_phase1_manifold.json` |
| **M6** | `track_2_temporal_dag/` | Cross-Turn Atomic Provenance Register (`0 B` KV growth, LRU Zipf stabilization) + Rank-16 Biaffine Precedence + `DAG-Guard` (`0.00%` cycles) | `results_temporal_dag.json`, `results_phase1_deep_math.json` |
| **M7** | `track_e_spatial_topology/` | Exact Minimal 2D/3D Spatial Kernel Rank ($r^* = 2D_{\mathrm{geo}} + 2$), 2-Hop Hard Peeling, Sub-ms `Spatial-Guard-2D/3D` (`0.27–0.34 ms`) | `results_spatial_topology.json` |
| **M8** | `track_f_asr_injection_firewall/` | Dual-Channel ASR Chernoff-Minimax Fusion ($w^*_{\mathrm{phon}}$) + `PIRC-1..4` Zero-Mutual-Information Indirect Injection Firewall (`0.00%` PGD hijack) | `results_asr_injection.json` |
| **M9** | `track_g_dynamic_react_loop/` | Dynamic ReAct `Field-Delta Keying`, Finite-Horizon Belief-Surrogate POMDP Stopping (`-63.86%` cost), `Loop-Guard + Brent` (`0.00%` cycle timeouts) | `results_dynamic_react.json` |

## One-Command Verification

```bash
OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES="" \
  python3 verification_v2/run_all_audits.py
```

Checks performed:
1. **SHA-256 manifest verification** against `verification_v2/SHA256SUMS.txt`.
2. **AST and runtime purity audit** across all 11 pure-CPU scripts (valid syntax, zero GPU/PyTorch/MLX/regex imports).
3. **9-module frozen-JSON invariant gate** verifying every headline bound, violation count (`0`), and 5-seed aggregate directly from the 11 frozen JSON files.
4. **Website and LaTeX macro parity** confirming `docs/data/psd2_tracks_metrics.json`, `paper_v2/tables/generated_v2_macros.tex`, and `docs/index.html` match the frozen JSONs with zero drift.

To re-execute an individual module from scratch, run its script inside its subdirectory with `OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""`.

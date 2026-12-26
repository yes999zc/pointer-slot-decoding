# Packed 4-Bit Apple Silicon MLX Edge Benchmark Report (`0.3B MCP + PSD`)

**Date:** 2026-12-22  
**Hardware:** Apple M2 Ultra (64 GB unified memory, macOS arm64, Metal GPU)  
**Runtime Stack:** Pure Apple MLX (`mlx 0.33.0` / `0.31.2`, `mlx-lm 0.32.2` / `0.31.3`, `safetensors`, `numpy`, **zero PyTorch at inference**)  
**Source Checkpoint:** Verified `0.3B MCP + PSD` release (`Bask2021/pointer-slot-decoding-0.3b-mcp`, `SHA256SUMS.txt` 33/33 OK), labeled **`psd_w4a16 (PTQ-floor)`** because Stage-3C's `ptq_valid_floor` guard retained the stronger Stage-3B backbone (`fused_model` and `qat_fused_model` have `max_abs_diff = 0.0`; `fused_heads` and `qat_fused_heads` tensors have `max_abs_diff = 0.0`, paired with `qat_fused_heads/heads_meta.json` W4A16 calibration & selection policy).

---

## 1. Conversion & Disk Footprint (`real_int4_mlx`)

Converted via `scripts/export_mlx_4bit.py` (`mlx_lm.convert --quantize --q-bits 4 --q-group-size 64 --q-mode affine`), matching PSD's Stage-3C zero-point-aligned affine group-64 quantization grid to `< 1e-8`, while keeping `dual_heads.safetensors` exact unquantized FP32.

| Artifact | Dtype / Format | Exact Bytes | Size (MiB / MB) |
| :--- | :--- | ---: | :---: |
| `model.safetensors` | `197` packed `uint32` 4-bit tensors + `507` BF16 norms/scales/biases (`4.502 bpw`) | `170,498,294` | `162.60 MiB` (`170.50 MB`) |
| `dual_heads.safetensors` | Exact unquantized `float32` (`509,984` params) | `2,041,224` | `1.95 MiB` (`2.04 MB`) |
| `tokenizer.json` + configs + metadata | JSON / Jinja | `4,826,666` | `4.60 MiB` (`4.83 MB`) |
| **Total Core Edge Package** | **True Packed 4-Bit MLX + FP32 Heads** | **`177,366,184`** | **`169.15 MiB` (`177.37 MB`)** |

- **Compression vs. BF16 (`578 MiB` backbone):** `3.55×` smaller backbone (`162.60 MiB` vs. `577.64 MiB`).
- **Tied Embeddings Verified:** `model.embed_tokens.weight` is packed to `[65536, 112] uint32` (`112 × 8 = 896`) with `[65536, 14]` BF16 scales/biases, reused via `embed_tokens.as_linear(last_h)` in Stage 2.
- **Sentinel Token Parity Verified:** `<|fim_prefix|>=65526`, `<|fim_middle|>=65527`, `<|box_start|>=65515`, `<|box_end|>=65516`, `<|fim_suffix|>=65528`, `<|im_end|>=65512` (100% identical to source HF tokenizer).

---

## 2. Full `N=600` (`K=32`) Quantization-Parity Regression Check (Synthetic MCP)

> **Post-Audit Scope Note (`v1.3.1`):** The deterministic server-name-disjoint `bfcl_mcp` split below is a **synthetic template-family benchmark** used here strictly to verify **packed 4-bit MLX vs. PyTorch W4A16 numerical/execution parity** (not an academic SOTA claim). For clean-room BFCL v4 (official 8-subset data, custom tool-disjoint split) results and failure-mode analysis, see `README.md` and `tech_report_en.pdf`.

Evaluated on the exact deterministic server-name-disjoint `bfcl_mcp` test split (isomorphic tool-family templates; `n_train=2400, n_valid=480, n_test=600, catalog_size=32, counterfactual_ratio=0.25, seed=42`; test servers: `linear`, `asana`, `s3`, `gcs`, `sentry`, `datadog`). Total wall time for all `600` samples: **`92.44 s`**.

| Variant | Precision / Kernel | E2E Exact (%) | Tool-ID Exact (%) | Raw S1 ID (%) | Arg EM (%) | Parallel Exact (%) | Abstention (%) | Escalate (%) | Halluc. (%) | Near-Neighbor Err (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`psd_w4a16 (PTQ-floor)` MLX 4-bit (this build)** | **Real packed `uint32` MLX 4-bit** | **68.83** | **80.50** | **82.00** | **67.44** | **57.73** | **100.00** | **0.00** | **0.00** | **0.00** |
| `psd_w4a16 (PTQ-floor)` (L4 reference) | Simulated BF16 fake-quant | 70.00 | 80.50 | 82.17 | 69.23 | 58.76 | 100.00 | 0.00 | 0.00 | 0.00 |
| `psd_bf16` (L4 reference) | Full BF16 (`~578 MiB`) | 74.67 | 82.17 | 82.50 | 75.38 | 73.20 | 100.00 | 6.67 | 0.00 | 0.00 |

> **`0.3B` Capacity & Checkpoint Notes:**
> - **Checkpoint provenance (`psd_w4a16 (PTQ-floor)`):** Because Stage-3C fell back to `ptq_valid_floor` on the released L4 checkpoint, this exported MLX bundle represents `psd_w4a16 (PTQ-floor)`. Compared against the A100 floor-protected `0.3B` `psd_qat_w4a16` run (`75.50%` E2E, `21.67%` Escalate), this MLX 4-bit PTQ-floor export trails by `-6.67 pp`, while falling within one standard deviation of the 3-seed (`42, 43, 44`) A100 `0.3B` `psd_qat_w4a16` macro mean (`71.78 ± 6.02%`).
> - **`0.3B` 2-way route collapse (`Escalate = 0.00%`):** At `0.3B` edge capacity, both the packed MLX 4-bit bundle and the L4 simulated W4A16 reference collapse the 3-way router (`exec` / `abstain` / `escalate`) to 2-way (`exec` / `abstain`), scoring `0.00%` on the `60` escalation queries while achieving `100.00%` on all `150` counterfactual abstentions (`0.00%` hallucination, `0.00%` near-neighbor errors). Scaling to `4B` eliminates this collapse (`100.00%` Escalate on `4B PSD QAT`).

### Direct Local Apple Silicon Parity (`N=64` Stratified Slice)
Deterministic stratified subset (`42` exec incl. `10` parallel, `16` counterfactual abstain, `6` escalate) evaluated locally on the same Apple M2 Ultra host:

| Comparison (`N=64`, `K=32`) | Route Agreement (%) | Tool-ID Agreement (%) | E2E Parsed-Call Agreement (%) |
| :--- | :---: | :---: | :---: |
| **MLX Packed 4-Bit vs. PyTorch Simulated W4A16 (MPS)** | **98.44** (`63/64`) | **98.44** (`63/64`) | **96.88** (`62/64`) |
| MLX Packed 4-Bit vs. PyTorch BF16 (MPS) | 96.88 (`62/64`) | 96.88 (`62/64`) | 85.94 (`55/64`) |
| PyTorch Simulated W4A16 vs. PyTorch BF16 (MPS) | 95.31 (`61/64`) | 95.31 (`61/64`) | 82.81 (`53/64`) |

The `-1.17 pp` E2E gap (`68.83%` vs. `70.00%`) with `0.00 pp` Tool-ID gap (`80.50%` vs. `80.50%`) between real packed 4-bit MLX and L4 simulated W4A16 stems from MLX storing per-group `scales`/`biases` in `bfloat16` rather than `float32` and Metal vs. CUDA BF16 reduction order during Stage-2 argument generation.

---

## 3. Latency & Memory Profile (`K=32`, Pure MLX, Zero PyTorch)

Measured in an isolated PyTorch-free Python process (`sys.modules["torch"] = None` verified, `torch_imported = false`):
- **Cold Model Load Time:** `379.9–440.6 ms`
- **Peak Process RSS (`peak_rss_mb`):** `402.9 MiB` (standalone demo) / **`428.4 MiB`** (full `N=600` eval + KV snapshots)
- **Peak MLX Metal GPU Memory (`peak_mlx_metal_mb`):** `415.7 MiB` (standalone demo) / **`1,166.6 MiB`** (full `N=600` eval, Apple Silicon unified memory GPU peak)
- **Static `K=32` Prefix Prefill (once per catalog):** `64.65 ms` p50

### 3.1 Standalone PSD Latency Breakdown (`K=32`, Apple M2 Ultra)

| Slice (`K=32`) | Mode | N | Stage-1 p50 (ms) | Stage-2 p50 (ms) | E2E p50 (ms) | E2E p95 (ms) | Mean Gen Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Abstain (Counterfactual)** | **Warm KV** | 32 | **39.29** | **0.00** | **39.29** | **96.23** | **0.0** |
| **Escalate** | **Warm KV** | 12 | **37.50** | **0.00** | **37.50** | **39.14** | **0.0** |
| **Exec (Single-Tool)** | **Warm KV** | 24 | **36.86** | **45.28** | **79.80** | **118.22** | **10.75** |
| **Exec (All: Single + Parallel)** | **Warm KV** | 32 | **37.31** | **61.20** | **101.88** | **320.26** | **20.88** |
| **Exec (Parallel 2-Tool)** | **Warm KV** | 16 | **37.86** | **140.22** | **176.89** | **340.74** | **41.44** |
| Exec (All: Single + Parallel) | Cold Prefill | 32 | 87.09 | 58.24 | 157.40 | 436.57 | 22.69 |
| Abstain (Counterfactual) | Cold Prefill | 32 | 143.45 | 0.00 | 143.45 | 467.87 | 0.0 |

- Warm `abstain` exits in `39.29 ms` p50 (`0` tokens), which is `2.59×` faster than warm `exec` (`101.88 ms`) and `4.50×` faster than warm parallel `exec` (`176.89 ms`).

### 3.2 Same-Hardware Apple M2 Ultra MLX 4-Bit Control: `AR+GBNF` vs. `PSD` (Warm KV)

To provide a 100% fair **same-hardware** comparison (zero cross-GPU comparison against NVIDIA L4), both `AR+GBNF` and `PSD` were benchmarked interleaved per sample on the **exact same Apple M2 Ultra chip and identical packed 4-bit `model.safetensors`** inside one zero-PyTorch process (`scripts/bench_mlx_ar_vs_psd.py`, artifact: [`experiments/phase14_mlx/mlx_m2ultra_ar_vs_psd_latency.json`](../experiments/phase14_mlx/mlx_m2ultra_ar_vs_psd_latency.json), `torch_imported = false`, `max_additivity_err_ms = 0.0`). Because `model.safetensors` is a PSD-trained checkpoint, `AR+GBNF` is teacher-forced to the **canonical matched `0.3B` MCP target tokens** under live `K+2` `ExactStringTrie` + `PureBalancedJsonGrammar` masking (`ABSTAIN` = `3` tokens, `ESCALATE` = `4` tokens, `exec` = mandatory `tool_id=` Trie tokens + identical canonical JSON argument tokens), isolating pure architectural and decoding latency on the same 4-bit weights.

| Slice (`K=32`, Warm KV, M2 Ultra 4-bit) | N | Paradigm | Mean Gen Tokens (`ID + Arg`) | Stage-1 p50 (ms) | Stage-2 p50 (ms) | E2E p50 (ms) | E2E p95 (ms) | PSD vs. AR E2E (`p50`) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Abstain (Counterfactual, 0-tok early exit)** | 32 | `AR+GBNF` (matched `ABSTAIN`) | `3.00` (`3.00 + 0.00`) | `14.70` | `15.57` | `30.46` | `36.04` | — |
| **Abstain (Counterfactual, 0-tok early exit)** | 32 | **`PSD` (matched / live)** | **`0.00`** (`0.00 + 0.00`) | `39.49` / `41.24` | **`0.00`** / **`0.00`** | `39.49` / `41.24` | `41.22` / `42.86` | `0.77×` / `0.74×` |
| **Escalate (0-tok early exit)** | 12 | `AR+GBNF` (matched `ESCALATE`) | `4.00` (`4.00 + 0.00`) | `14.28` | `20.24` | `34.54` | `37.82` | — |
| **Escalate (0-tok early exit)** | 12 | **`PSD` (matched / live)** | **`0.00`** (`0.00 + 0.00`) | `39.13` / `41.36` | **`0.00`** / **`0.00`** | `39.13` / `41.36` | `39.95` / `41.91` | `0.88×` / `0.84×` |
| **Exec (Single-Tool, matched args)** | 24 | `AR+GBNF` (matched) | `19.67` (`5.21 + 14.46`) | `14.42` | `94.52` | `109.32` | `156.81` | — |
| **Exec (Single-Tool, matched args)** | 24 | **`PSD` (matched / live)** | **`14.46`** / `12.46` (`0 + Arg`) | `37.92` / `39.56` | **`71.27`** / `57.22` | `111.12` / **`95.40`** | `159.63` / `151.02` | `0.98×` / **`1.15×`** |
| **Exec (All: Single + Parallel, matched args)** | 32 | `AR+GBNF` (matched) | `27.03` (`7.06 + 19.97`) | `15.07` | `112.11` | `127.18` | `295.82` | — |
| **Exec (All: Single + Parallel, matched args)** | 32 | **`PSD` (matched / live)** | **`19.97`** / `22.75` (`0 + Arg`) | `39.70` / `41.68` | **`92.16`** / `74.15` | `131.60` / **`114.27`** | **`268.90`** / `394.71` | `0.97×` / **`1.11×`** |
| **Exec (Parallel 2-Tool, matched args)** | 16 | `AR+GBNF` (matched) | `46.69` (`12.38 + 34.31`) | `17.18` | `226.64` | `243.48` | `316.21` | — |
| **Exec (Parallel 2-Tool, matched args)** | 16 | **`PSD` (matched / live)** | **`34.31`** / `42.31` (`0 + Arg`) | `40.87` / `42.80` | **`181.85`** / `181.72` | **`221.54`** / **`223.95`** | **`310.45`** / `417.05` | **`1.10×`** / **`1.09×`** |
| **Overall Natural Mix (`65/25/10`)** | 32 | `AR+GBNF` (matched) | `19.00` (`5.78 + 13.22`) | `14.69` | `81.81` | `94.99` | `251.56` | — |
| **Overall Natural Mix (`65/25/10`)** | 32 | **`PSD` (matched / live)** | **`13.22`** / `15.41` (`0 + Arg`) | `39.53` / `41.21` | **`58.83`** / `48.15` | `96.84` / **`84.96`** | **`233.96`** / `340.72` | `0.98×` / **`1.12×`** |

**Same-Hardware Summary (Apple M2 Ultra `800 GB/s` Unified Memory):**
- **Stage-2 decode is faster for PSD across every slice:** PSD eliminates `3.0–12.4` autoregressive route/tool-ID tokens per request (`0.00 ms` vs. `15.57 ms` on `abstain`, `71.27 ms` vs. `94.52 ms` on single-tool `exec`, `181.85 ms` vs. `226.64 ms` on parallel `exec`, and `58.83 ms` vs. `81.81 ms`, or `1.39×` faster Stage 2, on natural `65/25/10` traffic), while cutting live grammar-mask overhead roughly in half (`2.42 ms` vs. `6.70 ms` p50 on natural traffic; `8.47 ms` vs. `17.74 ms` on parallel exec).
- **Warm Stage-1 suffix trade-off defines the M2 Ultra break-even (~5–6 saved tokens):** Because PSD's `entity_first` query-conditioned sentinel suffix is `~361` tokens vs. AR's `~45` tokens, warm Stage-1 adds `+24.8 ms` (`39.5 ms` vs. `14.7 ms`). On M2 Ultra's `800 GB/s` bus where 0.3B 4-bit decodes at `~4.5 ms/token`, exact 3-token `ABSTAIN` (`30.46 ms`) is faster than PSD's `39.49 ms` 0-token exit (`0.77×`), single-tool / natural traffic reaches **E2E parity** (`96.84 ms` vs. `94.99 ms` matched; `84.96 ms` live PSD, `1.12×`) with **`1.08×` faster p95 tail**, and parallel 2-tool dispatch (`12.38` saved tokens) gives PSD a clean **`1.10×` E2E win** (`221.54 ms` vs. `243.48 ms`).

---

## 4. GGUF & MNN Feasibility Summary

Full analysis and reproducible export commands are documented in [`docs/EDGE_FORMATS_REPORT.md`](EDGE_FORMATS_REPORT.md):
- **GGUF / `llama.cpp`:** `libllama 1.2.0` (build `13368`) natively supports `qwen3` and exposes `llama_set_embeddings` / `llama_get_embeddings_ith` + KV continuation, but `convert_hf_to_gguf.py` and Python `gguf` are not installed locally, `Q4_K_M` diverges from PSD's affine group-64 grid, and standard GGUF runners (`llama-cli`, Ollama, LM Studio) cannot mount `dual_heads.safetensors`. Not shipped untested.
- **Alibaba MNN (`MNN-LLM`):** Close quantization-grid match (`--quant_bit 4 --quant_block 64 --asymmetric`), but neither `MNNConvert` nor `llmexport.py` is installed locally (requires CMake source build + custom C++ `MNN::Transformer::Llm` dual-head harness). Not shipped untested.

---

## 5. Reproducibility & Verification Commands

```bash
# Export a packed 4-bit MLX bundle from a fused PSD checkpoint
python3 scripts/export_mlx_4bit.py \
  --src-dir /path/to/mnn-pocket-0.3b-mcp-psd \
  --out-dir /path/to/mnn-pocket-0.3b-mcp-psd-mlx-4bit \
  --bits 4 --group-size 64 --mode affine

# Run standalone zero-PyTorch demo from the exported bundle
python3 /path/to/mnn-pocket-0.3b-mcp-psd-mlx-4bit/demo_mlx_4bit.py --bench-runs 10

# Run same-hardware Apple Silicon MLX 4-bit AR+GBNF vs. PSD latency control (zero PyTorch)
python3 scripts/bench_mlx_ar_vs_psd.py \
  --bundle-dir /path/to/mnn-pocket-0.3b-mcp-psd-mlx-4bit \
  --test-json /path/to/bfcl_mcp_test_k32.json \
  --out-json experiments/phase14_mlx/mlx_m2ultra_ar_vs_psd_latency.json

# Run repository unit tests, lint, and hygiene check
pytest tests/test_mlx_runtime.py
ruff check src/ptrslot/backends/mlx_runtime.py scripts/export_mlx_4bit.py scripts/bench_mlx_ar_vs_psd.py examples/demo_mlx_4bit.py tests/test_mlx_runtime.py
python3 scripts/check_repo_hygiene.py
```

# Benchmark #1: Multi-Entity Home Control (Read-Only Aggregate Snapshot)

This directory stores strictly **anonymized aggregate metrics** imported read-only from the edge companion runtime via [home_control_readonly.py](../../src/ptrslot/benchmarks/home_control_readonly.py).

## Privacy & Isolation Contract
- **Read-only source access**: the edge companion runtime is never modified by any script in `pointer-slot-decoding`.
- **Zero private household leakage**: No raw entity catalogs, no raw user utterances, no per-case failure dumps, and no personal file paths are ever copied into `baseline_summary.json` or this README.
- **Automated enforcement**: Both `home_control_readonly.py` (`assert_no_private_leak`) and `scripts/check_repo_hygiene.py` hard-fail if any private household marker or personal path appears.

## Summary of Imported Aggregate Results (`baseline_summary.json`)

### 1. Round 2 Empirical Diagnosis (`eval_120`, 10-tool, zero-leakage)
- **Quantization Asymmetry (MNN-Pocket-0.3B, 303M):**
  - Autoregressive LoRA (Free) under PTQ 4-bit: entity hallucination spikes **3x** (`3.33% -> 10.00%`), E2E drops `56.67% -> 54.17%`, 3-seed pairwise flip jumps `29.2% -> 45.0%`.
  - Pointer Head under PTQ 4-bit: `target_entity` accuracy remains invariant (**`96.7% -> 96.7%`**), entity hallucination **`0.0%`**, 3-seed pairwise flip **`2.5%` (BF16) / `5.0%` (4-bit)**.
- **Near-Neighbor Ceiling of Pure AR + Dynamic Trie (`Qwen3-0.6B-4bit + Trie`):**
  - Eliminates hallucination (`3.33% -> 0.00%`), lifting E2E to `85.83%`, but **`84.6%`** (11/13) of remaining device-control errors are near-neighbor confusions and 3-seed pairwise flip remains **`31.7%`** (`42.5%` any-flip).

### 2. Round 3 Two-Stage PSD (`eval_120`, 10-tool, MNN-Pocket-0.3B + 2.04 MB Heads)
| Variant | Disk / Heads | E2E (Fixed Decoder) | Entity Exact | Real40 E2E | Entity 3-Seed Flip | E2E ECE / Brier (Cal) | Peak RSS (Pure MLX) | Warm E2E p50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 Fused | 584.13 / 2.04 MB | 95.00% (114/120) | 96.67% | 95.0% (38/40) | 4.17% | 0.0379 / 0.0335 | 824.92 MB | 61.93 ms |
| PTQ 4-bit | 169.14 / 2.04 MB | 94.17% (113/120) | 95.83% | 92.5% (37/40) | 6.67% | 0.0480 / 0.0518 | 397.84 MB | 52.62 ms |
| **Self-OPD QAT 4-bit** | **169.14 / 2.04 MB** | **98.33% (118/120)** | **100.00%** | **100.0% (40/40)** | **0.00%** | **0.0183 / 0.0165** | **395.69 MB** | **51.55 ms** |

### 3. Commercial Multi-Domain Suite (`v3.8_clean`, `eval_500`, 17-tool — **PROVISIONAL**)
> **Status: `provisional`** — the edge companion runtime is undergoing ~2 final refinement rounds. Refresh cleanly with a single command once finalized.

| Variant | Disk | `eval_500` E2E | 60-Entity 3-Seed Flip (M9) | E2E ECE / Brier (Cal) | Standalone Peak RSS | Warm E2E p50 (Real40) |
|---|---:|---:|---:|---:|---:|---:|
| `fused_bf16` | 584.14 MB | 97.8% (489/500) | 0.0% | 0.0114 / 0.0165 | — | — |
| `ptq_4bit` | 169.15 MB | 96.6% (483/500) | 0.0% | 0.0117 / 0.0208 | 400.05 MB | 47.29 ms |
| `qat_4bit` | 169.15 MB | 98.4% (492/500) | 0.0% | 0.0054 / 0.0106 | 401.14 MB | 48.03 ms |
| **`qat_4bit_policy`** | **169.15 MB** | **98.4% (492/500)** | **0.0%** | **0.0054 / 0.0106** | **382.22 MB** | **50.53 ms** |

## Refreshing After a Future the edge companion runtime Release

```bash
.venv/bin/python -m ptrslot.benchmarks.home_control_readonly \
    --vesta-root /path/to/edge-companion-runtime \
    --version-tag v3.10 \
    --status final \
    --v3-eval-dir /path/to/edge-companion-runtime/build/v3_10/eval \
    --out experiments/benchmark1_home_control/baseline_summary.json
```

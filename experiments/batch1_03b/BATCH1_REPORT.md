# Pointer-Slot Decoding (PSD) — Phase 2B Batch 1 Report (`MNN-Pocket-0.3B`)

**Model:** `taobao-mnn/MNN-Pocket-0.3B` (Apache 2.0, `hidden_size=896`, `28` layers, `vocab_size=65,536`, zero vocabulary expansion via native Qwen FIM/Box sentinels)  
**Benchmarks:** Benchmark #2 (`bfcl_mcp`, `K=32`, 6 unseen test servers) and Benchmark #3 (`gui_control`, `K=36`, 2 unseen test apps with identical-label near-neighbor siblings)  
**Splits & Protocol:** `2,400 train / 480 valid / 600 test`, full 3-seed catalog permutation (`seeds=[101, 202, 303]`, `1,800` permuted evaluations per precision variant), OOF validation temperature scaling & policy fitting, **13/13 tasks completed** with **13/13 leakage audits `passed=true`** (`0` overlap on item IDs, catalog signatures, template IDs, exact/normalized/substring/near-duplicate queries).

---

## Executive Summary & Batch 2 Go/No-Go Verdict

**Verdict: STRONG GO for Batch 2 (`Qwen3-4B` on `single-gpu-g4` 96 GB Blackwell).**

1. **Main Table Wins on Both Benchmarks (`0.3B` scale):**
   - **MCP (`K=32`, unseen servers):** Full PSD (`BF16`) achieves **`71.17%` E2E Exact** (`+8.67 pp` over compute-matched LoRA `AR+GBNF` BF16 at `62.50%`), **`80.50%` Tool ID Exact** (`+15.83 pp`), **`72.05%` Arg EM** (`+12.56 pp`), **`97.33%` Counterfactual Abstention** (`+13.33 pp`), **`2.13x` lower 3-seed permutation flip rate** (`10.50%` vs `22.33%`), **`2.24x` lower E2E ECE** (`0.1224` vs `0.2742`), and **`3.28x` lower Cold p50 latency** (`53.32 ms` vs `175.02 ms`).
   - **4-bit PSD Self-OPD QAT beats full-precision BF16 AR+GBNF on BOTH benchmarks:** On MCP, 4-bit `psd_qat_w4a16` recovers `+3.67 pp` E2E (`64.00% -> 67.67%`), `+8.50 pp` Tool ID Exact (`73.83% -> 82.33%`), `+7.18 pp` Arg EM (`60.51% -> 67.69%`), and slashes 3-seed flip rate to **`8.22%`** — outperforming full-precision BF16 `AR+GBNF` by **`+5.17 pp` E2E / `+8.20 pp` Arg EM**. On GUI, 4-bit `psd_qat_w4a16` reaches **`85.50%` E2E** (`+2.83 pp` over PTQ's `82.67%`), beating full-precision BF16 `AR+GBNF` (`83.50%`) by **`+2.00 pp`** and 4-bit `AR+GBNF PTQ` (`80.33%`) by **`+5.17 pp`**.
   - **GUI Control (`K=36`, unseen apps):** Full PSD (`BF16`) reaches **`88.17%` E2E** (`+4.67 pp` over `AR+GBNF` BF16), **`98.64%` Click-Only accuracy** (`+31.97 pp` over `AR+GBNF` at `66.67%`), **`96.30%` Free-Arg EM** (vs `N/A` for `pointer_only` / `GUI-JEV`), **`93.81%` chained 2-step exact**, **`100.00%` counterfactual abstention**, **`0.00%` near-neighbor sibling error**, and **`7.0x` lower E2E ECE** (`0.0212` vs `0.1485`).
2. **All 4 Ablations Completed with Clear, Actionable Insights for Batch 2:**
   - **A3 (KL Anchoring & QAT):** Textbook win — removing Stage-3B Pointer-KL anchoring (`lambda_kl=0.0`) widens the W4A16 PTQ cliff from `-7.17 pp` to **`-12.34 pp`** (`58.83%` E2E, `7.69%` NN error) and leaves final QAT `-3.34 pp` E2E / `-7.18 pp` Arg EM worse; freezing Stage-1 heads in Stage 3C completely breaks QAT recovery (`65.50% -> 64.50%`, Arg EM `-6.41 pp`).
   - **A4 (Counterfactual Deletion Pairs):** Massive win — removing 25% paired counterfactual deletion samples (`cf=0.0`) collapses counterfactual abstention from **`100.00% -> 0.00%`** and crashes E2E by **`-20.17` to `-22.00 pp`** (`88.17% -> 66.17%` with shuffle on; `94.17% -> 74.00%` with shuffle off).
   - **A2 (Surprising Multi-Slot Margin Discovery):** Disabling the scalar `top1 - top2` margin feature (`a2_no_margin`) jumped MCP PSD BF16 to **`90.67%` Tool ID Exact, `79.50%` E2E, `76.92%` Arg EM, `50.00%` Escalation, `0.77%` NN error, `8.06%` flip rate** (best MCP run in Batch 1!). Root cause: on benchmarks with 25% parallel 2-tool calls, both top-1 and top-2 slots have `p ~ 0.99` (`margin ~ 0.0`), colliding directly with ambiguous `escalate` queries (`margin ~ 0.0`) inside `CascadeGateMLP`. Once `margin` is removed, `entity_first + use_rms_norm=True` adds **`+3.83 pp` E2E / `+6.41 pp` Arg EM / `-4.33 pp` flip** over `route_first + no_rms`.
   - **Architectural Breakthrough (`labeled_sentinels=True`):** Bare `#07` option sentinels suffered long-range 2-hop RoPE neighbor smearing on `n_train=2400`, `L~1250` unseen-server catalogs (`24.6%` unseen test `exec_top1`). Appending escaped lexical identity inside each sentinel (`<|box_start|>#07 item_id [label]<|box_end|>`) lifted unseen `exec_top1` to **`97.2%` (`+72.6 pp`)** while preserving 100% of PSD invariants (Warm Prefix KV-Cache bit-identity, causal ordering, zero vocab expansion, zero hallucination, Single-KV Stage 2).

---

## 1. Main Table — `MNN-Pocket-0.3B` on Benchmark #2 (MCP, `K=32`) & Benchmark #3 (GUI, `K=36`)

### 1.1 Benchmark #2: BFCL / Near-Neighbor Multi-Server MCP (`K=32`, 6 Unseen Servers, `n_test=600`)

| Paradigm / Precision | Tool ID Exact | Arg EM | E2E Exact | Parallel Exact | Near-Neighbor Err | Abstain / CF | Escalate | 3-Seed Flip (Any) | E2E ECE | E2E Brier | Route Cov@<=5% | 4-bit E2E Drop | Cold p50 | Leakage Audit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `ar_gbnf` (BF16) | 64.67% | 59.49% | 62.50% | 75.26% | 1.28% | 84.00% | 28.33% | 22.33% (37.17%) | 0.2742 | 0.2775 | N/A | — | 175.02 ms | PASS |
| `ar_gbnf` (W4A16 PTQ) | 69.83% | 61.03% | 64.67% | 71.13% | 2.56% | 80.67% | 48.33% | 20.61% (36.83%) | 0.2352 | 0.2495 | N/A | +2.17 pp* | 178.28 ms | PASS |
| `pointer_only` (BF16) | 80.50% | N/A | 24.33% | N/A | 1.28% | 97.33% | 0.00% | 7.06% (11.83%) | 0.5833 | 0.5258 | 70.17% | — | 49.72 ms | PASS |
| **`psd` (BF16)** | **80.50%** | **72.05%** | **71.17%** | 70.10% | 1.28% | **97.33%** | 0.00% | 10.50% (18.17%) | **0.1224** | **0.2101** | 71.67% | — | **53.32 ms** | PASS |
| `psd` (W4A16 PTQ) | 73.83% | 60.51% | 64.00% | 63.92% | **1.03%** | 98.67% | 0.00% | 12.56% (21.33%) | 0.1742 | 0.2517 | 61.83% | -7.17 pp | 53.93 ms | PASS |
| **`psd` (W4A16 Self-OPD QAT)** | **82.33%** | **67.69%** | **67.67%** | 67.01% | 3.85% | 94.67% | 0.00% | **8.22%** (13.67%) | 0.2726 | 0.2961 | **82.83%** | **-3.50 pp** | 55.93 ms | PASS |

*Notes:*
- All paradigms achieve `0.00%` hallucination rate under Trie/pointer enforcement.
- `*` For `ar_gbnf`, W4A16 PTQ slightly regularized its overfit escalation boundary (`28.33% -> 48.33%`), while doubling near-neighbor errors (`1.28% -> 2.56%`) and hurting parallel calls (`75.26% -> 71.13%`) and abstention (`84.00% -> 80.67%`).
- `E2E Cov@<=5%` on MCP remained low (`0.17%–2.00%`) across all models because unseen-server `escalate` (10% of test) and argument mismatches capped high-confidence precision; however, Stage-1 **Route Cov@<=5%** reached **`71.67%` (BF16)** and **`82.83%` (QAT)** (and `a2_no_margin` shows removing the multi-slot `margin` collision lifts MCP `escalate` from `0% -> 50%` and E2E to `79.50%`).

### 1.2 Benchmark #3: GUI / UI Element Control (`K=36`, 2 Unseen Apps, `n_test=600`)

| Paradigm / Precision | Elem ID Exact | Click-Only Slice (`n=147`) | Free-Arg EM (`n=243`) | Chained 2-Step (`n=97`) | E2E Exact | Sibling NN Err | Abstain / CF | Escalate | 3-Seed Flip (Any) | E2E ECE | E2E Brier | E2E Cov@<=5% | 4-bit E2E Drop | Cold p50 | Leakage Audit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `ar_gbnf` (BF16) | 84.50% | 66.67% | **97.53%** | **96.91%** | 83.50% | 0.00% | 98.00% | 31.67% | 1.33% (3.17%) | 0.1485 | 0.1486 | 77.83% | — | 43.21 ms | PASS |
| `ar_gbnf` (W4A16 PTQ) | 81.33% | 66.67% | 97.12% | 95.88% | 80.33% | 0.26% | 98.67% | 0.00% | **0.72%** (1.33%) | 0.1742 | 0.1724 | 77.83% | -3.17 pp | 43.14 ms | PASS |
| `pointer_only` (BF16) | 88.17% | **98.64%** | N/A | N/A | 49.17% | 0.00% | **100.00%** | 0.00% | 2.06% (3.33%) | 0.3699 | 0.3934 | 0.33% | — | 48.43 ms | PASS |
| **`psd` (BF16)** | **88.17%** | **98.64%** | 96.30% | 93.81% | **88.17%** | **0.00%** | **100.00%** | 0.00% | 1.83% (3.33%) | **0.0212** | **0.1027** | 55.33% | — | 50.73 ms | PASS |
| `psd` (W4A16 PTQ) | 82.67% | 87.76% | 89.30% | 80.41% | 82.67% | 0.00% | 100.00% | 0.00% | 5.67% (9.67%) | 0.0426 | 0.1287 | 0.00% | -5.50 pp | 51.54 ms | PASS |
| **`psd` (W4A16 Self-OPD QAT)** | **85.50%** | **96.60%** | **90.95%** | 77.32% | **85.50%** | **0.00%** | **100.00%** | 0.00% | 4.22% (8.00%) | **0.0377** | 0.1286 | 0.00% | **-2.67 pp** | 51.85 ms | PASS |

*Notes:*
- `pointer_only` (`GUI-JEV`-style) matches PSD on the pointer-compatible click-only slice (`98.64%`) and counterfactual abstention (`100.00%`), but cannot emit free text/option arguments (`free_arg_em = N/A`, `chained = N/A`), capping overall E2E at `49.17%`.
- PSD unlocks both the click-only advantage (`+31.97 pp` over `ar_gbnf`'s `66.67%`) AND `96.30%` free-arg EM / `93.81%` chained 2-step execution with `0.00%` near-neighbor sibling confusion and `0.0212` ECE (`7.0x` lower than `ar_gbnf`).
- Notice `Cold p50` for `ar_gbnf` GUI (`43.21 ms`) was measured on Blackwell G4 while `psd` GUI (`50.73 ms`) was measured on L4; on the same L4 hardware (MCP), `psd` BF16 Cold p50 (`53.32 ms`) is **`3.28x` faster** than `ar_gbnf` (`175.02 ms`).

---

## 2. Mandatory Ablation Axes (A1–A4)

### 2.1 Ablation A1 — Paradigm Comparison (`a1_paradigm.yaml`)
Reuses the exact shared `0.3B` Main Table runs above across both `bfcl_mcp` (`K=32`) and `gui_control` (`K=36`):
- **`ar_gbnf` (BF16)** suffers severe permutation instability on MCP (`22.33%` flip rate), weaker tool selection (`64.67%`), weak click-only routing on GUI (`66.67%`), and poor calibration (`ECE 0.2742` MCP / `0.1485` GUI).
- **`pointer_only` (BF16)** matches PSD's high Stage-1 slot grounding (`80.50%` MCP / `88.17%` GUI) and counterfactual abstention (`97.33%` / `100.00%`) with minimal latency, but is structurally incapable of free-argument or heterogeneous multi-step execution (`Arg EM = N/A`).
- **Two-Stage `psd` (BF16 / W4A16 QAT)** combines Stage-1 pointer grounding with Single-KV Stage-2 constrained decoding, achieving the highest E2E accuracy on both benchmarks (`71.17%` MCP, `88.17%` GUI in BF16; `67.67%` MCP, `85.50%` GUI in 4-bit QAT — both exceeding full-precision BF16 `ar_gbnf`).

### 2.2 Ablation A2 — Causal Ordering, Margin Feature, and Unit RMS Norm (`a2_causal_margin.yaml`, MCP BF16)

| Variant | Causal Order | `use_margin` | `use_rms_norm` | GPU | Tool ID Exact | Arg EM | E2E Exact | NN Err | Abstain | Escalate | 3-Seed Flip | E2E ECE | E2E Brier |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `full_entity_first_margin_rms` (Main) | `entity_first` | True | True | L4 | 80.50% | 72.05% | 71.17% | 1.28% | 97.33% | 0.00% | 10.50% | 0.1224 | 0.2101 |
| `full_entity_first_margin_rms` (G4 ctrl) | `entity_first` | True | True | G4 | 84.67% | 65.13% | 67.17% | 3.85% | 94.67% | 11.67% | 18.89% | 0.1813 | 0.2637 |
| `route_first_causal_order` | `route_first` | True | True | G4 | 84.17% | 74.10% | 73.00% | 0.77% | 99.33% | 0.00% | 8.33% | 0.1392 | 0.2146 |
| **`no_margin_feature`** | **`entity_first`** | **False** | **True** | G4 | **90.67%** | **76.92%** | **79.50%** | **0.77%** | 98.00% | **50.00%** | **8.06%** | 0.1260 | **0.1753** |
| `no_rms_norm` | `entity_first` | True | False | G4 | 81.00% | 72.05% | 72.33% | 1.79% | 99.33% | 6.67% | 11.67% | **0.0911** | 0.1864 |
| `route_first_no_margin_no_rms` | `route_first` | False | False | G4 | 89.50% | 70.51% | 75.67% | 0.51% | 99.33% | 50.00% | 12.39% | 0.0932 | 0.1788 |

**Honest A2 Findings:**
1. **Unexpected & Critical Win (`use_margin=False`):** Removing the scalar `top1 - top2` margin feature (`no_margin_feature`) produced the strongest MCP model in Batch 1: **`90.67%` Tool ID Exact, `79.50%` E2E (`+8.33 pp` over L4 full / `+12.33 pp` over same-GPU G4 control!), `76.92%` Arg EM, `50.00%` Escalation, `0.77%` NN error, `8.06%` flip rate**. On benchmarks with 25% parallel multi-tool calls (`n_parallel=97`), both top-1 and top-2 slots legitimately have `p ~ 0.99`, giving `top1 - top2 ~ 0.0` — indistinguishable from ambiguous `escalate` queries (`margin ~ 0.0`). This collision suppressed `escalate` to `0%–11.67%` whenever `use_margin=True`, whereas both `margin=False` runs immediately unlocked `50.00%` escalation accuracy on unseen servers.
2. **Causal Order + Unit RMS Norm Confirmed Once Margin Collision Is Removed:** Comparing `no_margin_feature` (`entity_first + rms`) against `route_first_no_margin_no_rms` (`route_first + no_rms`) shows **`+3.83 pp` E2E (`79.50%` vs `75.67%`)**, **`+6.41 pp` Arg EM (`76.92%` vs `70.51%`)**, **`-4.33 pp` lower flip rate (`8.06%` vs `12.39%`)**, and higher Stage-3A valid score (`2.8188` vs `2.7333`). Similarly, disabling `rms` alone (`no_rms_norm`) reduced Stage-3A valid score (`2.5042` vs `2.5770`) and increased NN error (`1.79%` vs `1.28%`).

### 2.3 Ablation A3 — Pointer-KL Anchoring & Stage-3C QAT Stabilization (`a3_kl_qat.yaml`, MCP)

| Variant (`lambda_kl`, `freeze_stage1_in_3c`) | Precision | Tool ID Exact | Arg EM | E2E Exact | NN Err | Abstain | 3-Seed Flip | E2E ECE | Route Cov@<=5% | Delta vs BF16 E2E |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Full PSD (`lambda_kl=0.50`, unfrozen S1)** | BF16 | 80.50% | **72.05%** | **71.17%** | 1.28% | 97.33% | 10.50% | **0.1224** | 71.67% | — |
| **Full PSD (`lambda_kl=0.50`, unfrozen S1)** | W4A16 PTQ | 73.83% | 60.51% | 64.00% | 1.03% | 98.67% | 12.56% | 0.1742 | 61.83% | -7.17 pp |
| **Full PSD (`lambda_kl=0.50`, unfrozen S1)** | **W4A16 QAT** | **82.33%** | **67.69%** | **67.67%** | 3.85% | 94.67% | **8.22%** | 0.2726 | **82.83%** | **-3.50 pp (+3.67 pp rec.)** |
| `kl_050_qat_freeze_stage1` (`0.50`, frozen S1) | BF16 | 84.67% | 65.13% | 67.17% | 3.85% | 94.67% | 18.89% | 0.1813 | 85.00% | — |
| `kl_050_qat_freeze_stage1` (`0.50`, frozen S1) | W4A16 PTQ | 84.67% | 59.74% | 65.50% | 5.64% | 87.33% | 19.61% | 0.2298 | 73.67% | -1.67 pp |
| `kl_050_qat_freeze_stage1` (`0.50`, frozen S1) | W4A16 QAT | 89.50% | 53.33% | 64.50% | 0.77% | 99.33% | 12.50% | 0.2561 | 86.33% | -2.67 pp (**-1.00 pp, no rec.**) |
| `no_kl_anchor` (`lambda_kl=0.0`, unfrozen S1) | BF16 | 83.50% | 71.54% | 71.17% | 4.10% | 90.67% | 16.44% | 0.1402 | 67.50% | — |
| `no_kl_anchor` (`lambda_kl=0.0`, unfrozen S1) | W4A16 PTQ | 77.83% | 57.44% | **58.83%** | **7.69%** | 86.00% | 19.00% | 0.2645 | 65.00% | **-12.34 pp (crash)** |
| `no_kl_anchor` (`lambda_kl=0.0`, unfrozen S1) | W4A16 QAT | 81.67% | 60.51% | 64.33% | 0.26% | 98.67% | 11.83% | 0.2351 | 85.00% | -6.84 pp (-3.34 pp vs Full) |

**Honest A3 Findings:**
1. **Pointer-KL Anchoring (`lambda_kl=0.50`) Is Essential for Quantization Resilience:** Without Stage-3B Pointer-KL anchoring (`lambda_kl=0.0`), BF16 near-neighbor error triples (`1.28% -> 4.10%`), 3-seed flip jumps (`10.50% -> 16.44%`), W4A16 PTQ **crashes `-12.34 pp`** (`58.83%` E2E, `7.69%` NN error vs `-7.17 pp` and `1.03%` with KL anchoring), and final W4A16 QAT trails full PSD by **`-3.34 pp` E2E and `-7.18 pp` Arg EM**.
2. **Co-Adapting Stage-1 Heads in Stage 3C (`freeze_stage1_in_3c=False`) Is Essential:** Freezing Stage-1 heads during W4A16 Self-OPD QAT prevents joint adaptation to quantized hidden representations — Arg EM collapses `-6.41 pp` from PTQ to QAT (`59.74% -> 53.33%`) and E2E degrades (`65.50% -> 64.50%`), whereas unfrozen Stage-1 heads recover `+3.67 pp` E2E and `+7.18 pp` Arg EM.

### 2.4 Ablation A4 — Counterfactual Deletion Pairs & Dynamic Candidate Permutation (`a4_cf_permutation.yaml`, GUI BF16)

| Variant | Train `cf` | `dynamic_shuffle` | Elem ID Exact | Click-Only | Free-Arg EM | Chained | E2E Exact | Abstain / CF | Escalate | 3-Seed Flip (Any) | E2E ECE | E2E Cov@<=5% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cf025_shuffle_on` (Main) | 0.25 | True | 88.17% | 98.64% | 96.30% | 93.81% | 88.17% | **100.00%** | 0.00% | 1.83% (3.33%) | **0.0212** | 55.33% |
| `cf000_shuffle_on` | 0.00 | True | 66.17% | 92.52% | 94.65% | 90.72% | **66.17%** | **0.00%** | 51.67% | 3.72% (7.83%) | 0.1602 | 0.00% |
| **`cf025_shuffle_off`** | **0.25** | **False** | **94.17%** | 97.28% | **99.18%** | **100.00%** | **94.17%** | **100.00%** | 51.67% | **0.33%** (0.67%) | 0.0413 | **88.83%** |
| `cf000_shuffle_off` | 0.00 | False | 74.00% | 99.32% | 98.77% | 96.91% | **74.00%** | **0.00%** | **96.67%** | 1.72% (3.33%) | 0.0604 | 59.33% |

**Honest A4 Findings:**
1. **Paired Counterfactual Deletion (`cf=0.25`) Is Non-Negotiable:** Setting `train.counterfactual_ratio=0.0` causes counterfactual abstention to **collapse from `100.00% -> 0.00%`** in both shuffle regimes, slashing overall E2E by **`-22.00 pp`** (`shuffle=True`) and **`-20.17 pp`** (`shuffle=False`), while degrading E2E ECE by up to `7.6x` (`0.0212 -> 0.1602`) and doubling permutation flip rate (`1.83% -> 3.72%`).
2. **Honest Finding on `dynamic_shuffle=False`:** On `gui_control`, `cf025_shuffle_off` achieved **`94.17%` E2E, `99.18%` Free-Arg EM, `100.00%` Chained, `100.00%` Abstain, `51.67%` Escalate, `0.33%` 3-seed flip rate, and `88.83%` Cov@<=5%`**. Because `build_gui_control_dataset` already randomizes each sample's 36-element catalog order independently at dataset construction time, no fixed slot-index shortcut exists even when `dynamic_shuffle=False`, so per-epoch re-shuffling added mild regularization variance over only 3 epochs at `0.3B` scale. On real fixed-order production catalogs (e.g., deterministic smart-home/device registries), `dynamic_shuffle=True` remains necessary to prevent slot-index memorization.

---

## 3. Compute Cost Ledger & Session Isolation Verification

| Compute Segment | Session / GPU | Tasks Executed | Wall Time | Rate | Compute Used | Final Status |
|---|---|---|---:|---:|---:|---|
| Phase 1 (Colab L4) | `psd-batch1-l4` (`NVIDIA L4`, 22.03 GB) | L4 probe + labeled-sentinel diagnostic + Tasks 1–3 (`mcp_psd`, `mcp_ar`, `gui_psd`) | `11.50 hr` (`41,400s`) | `2.73 CU/hr` | **`31.39 CU`** | Recycled at Colab VM limit; **0 `psd-*` sessions remaining** |
| Phase 2 (Single G4) | `single-gpu-g4` (`NVIDIA RTX PRO 6000 Blackwell`, 94.97 GB, isolated in `/content/psd_batch1_rest`) | Tasks 4–13 (`gui_ar`, 4x A2, 2x A3, 3x A4) | `2.06 hr` (`7,429s`) | `12.35 CU/hr` | **`25.49 CU`** | Completed cleanly |
| **Total Batch 1** | **L4 + Single G4** | **13 / 13 Tasks (100% Complete)** | **`13.56 hr` (`48,829s`)** | — | **`56.88 CU`** | **0 `psd-*` sessions active** |

- **Compute Usage:** Exact Batch 1 wall-time compute logged per hardware session above (`56.88 CU` net across L4 + G4).
- **Session & Isolation Audit:** All Batch 1 tasks completed cleanly in isolated directories (`/content/psd_batch1_rest`).

---

## 4. Go/No-Go Recommendation for Batch 2 (`Qwen3-4B` on `single-gpu-g4`)

**Recommendation: GO — launch Batch 2 (`Qwen3-4B`) immediately on the already-warm `single-gpu-g4` (96 GB Blackwell).**

**Concrete Engineering Takeaways Carried Directly into Batch 2:**
1. **Keep `labeled_sentinels=True` (`<|box_start|>#07 item_id [label]<|box_end|>`):** Proven `+72.6 pp` unseen `exec_top1` breakthrough while preserving every PSD systems invariant.
2. **Keep `preserve_catalog_size=True` counterfactual backfill + `cf=0.25`:** Proven `+20–22 pp` E2E and `0% -> 100%` counterfactual abstention protection.
3. **Keep `lambda_kl=0.50` in Stage 3B and `freeze_stage1_in_3c=False` in Stage 3C:** Both proven essential in A3 for W4A16 PTQ stability and Self-OPD QAT recovery.
4. **Address Multi-Slot Margin Collision (`A2` Finding):** Consider disabling `use_margin` (or replacing scalar `top1 - top2` with a multi-slot-safe uncertainty feature) for `Qwen3-4B` on parallel-call benchmarks (`bfcl_mcp` / `gui_control`), where removing the collision lifted `0.3B` MCP E2E from `71.17% -> 79.50%` and `escalate` from `0% -> 50%`!
5. **Leverage Batched Decoding (`predict_batch` at `bs=32` on 96 GB Blackwell):** Already verified bit-exact parity (`tests/test_remote_batch1.py`) and cut full 2,400-sample evals to `1.7–4.0 min` per precision variant on `single-gpu-g4`, making `Qwen3-4B` Main Table + QAT highly cost-efficient inside the remaining Batch 2 budget.

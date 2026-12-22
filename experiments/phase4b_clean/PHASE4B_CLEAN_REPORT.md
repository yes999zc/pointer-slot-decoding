# Phase 4B Clean Remediation Report (Single-GPU A100-40GB `vesta-g4`)

- **Git Commit Base:** `eff6142` (branch `yes999zc/phase4b-a100-03b-4b-clean` — zero code modifications to audited `eff6142` logic)
- **Hardware:** `NVIDIA A100-SXM4-40GB` (`40960 MiB`, single GPU for all measurements, `9.59 CU/hr`)
- **Session Window:** `2026-12-18 01:08:00 UTC` -> `2026-12-19 00:25:33 UTC` (`23.293 hr` = **`223.38 CU`**, under `228 CU` / `00:50 UTC` hard stop)
- **Final VM State:** `WARM_IDLE (0% util, 6 MiB VRAM, vm_keepalive PID 1543 alive hb_ok=True)`
- **Remote Pre-Flight Audit:** `5/5 PASSED (100.81s)`
- **Official `bfcl-eval==2026.3.23` Parity:** `100.00%` on all 1,893 real BFCL v4 samples (`0` disagreements), `100.00%` on 476 test gold (`0` disagreements), `100.00%` on 476 test perturbed (`0` disagreements); dotted-name backend verified `official_bfcl_eval`.

## 1. Headline Clean Leak-Free Official BFCL v4 (`0.3B` & `4B`, `N=476` Test)

Both `0.3B` and `4B` pass `leakage_audit.passed == True` and `rendered_prompt_audit_passed == True` (zero `bfcl_category=` oracle strings in rendered prompts), include apples-to-apples full-parameter `ar_gbnf_qat_w4a16`, and record synchronized 3-slice latency on the identical A100-40GB.

### 1.1 MNN-Pocket-0.3B (Official BFCL v4)
- Wall time: `17583.3s` (`4.884 hr` = `46.84 A100 CU`), Peak VRAM: `6.973 GB`

| Paradigm | Precision | Quant Backend | AST Acc (%) | Multiple | Live Multi | Parallel | Par. Multi | Irrelevance | ID Exact (%) | Halluc (%) | Pair/Any Flip (%) | OOF ECE | Cov@<=5% (%) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ar_gbnf` | `bf16` | `none_bf16` | **37.18** | 35.42 | 17.68 | 56.94 | 14.93 | 100.00 | 72.27 | 0.00 | 28.29/40.76 | 0.5937 | 11.76 |
| `ar_gbnf_ptq_w4a16` | `ptq_w4a16` | `simulated_bf16_fake_quant` | **37.18** | 39.58 | 17.13 | 51.39 | 17.91 | 98.33 | 74.37 | 0.00 | 31.02/42.23 | 0.5863 | 10.50 |
| `ar_gbnf_qat_w4a16` | `qat_w4a16` | `simulated_bf16_fake_quant` | **35.71** | 35.42 | 18.23 | 47.22 | 13.43 | 100.00 | 71.01 | 0.00 | 27.38/39.92 | 0.6225 | 11.13 |
| `pointer_only` | `bf16` | `none_bf16` | **12.61** | 0.00 | 0.00 | 0.00 | 0.00 | 100.00 | 88.24 | 0.00 | 7.42/12.39 | 0.6680 | 0.00 |
| `psd_bf16` | `bf16` | `none_bf16` | **29.83** | 36.46 | 14.36 | 23.61 | 5.97 | 100.00 | 75.21 | 0.00 | 38.66/53.78 | 0.4956 | 0.00 |
| `psd_ptq_w4a16` | `ptq_w4a16` | `simulated_bf16_fake_quant` | **23.53** | 25.00 | 7.73 | 18.06 | 1.49 | 100.00 | 71.85 | 0.00 | 41.39/56.30 | 0.5471 | 0.00 |
| `psd_qat_w4a16` | `qat_w4a16` | `simulated_bf16_fake_quant` | **34.87** | 44.79 | 14.92 | 37.50 | 13.43 | 100.00 | 80.25 | 0.00 | 36.48/49.16 | 0.4849 | 0.00 |

### 1.2 Qwen3-4B (Official BFCL v4)
- Wall time: `22924.3s` (`6.368 hr` = `61.07 A100 CU`), Peak VRAM: `32.266 GB`

| Paradigm | Precision | Quant Backend | AST Acc (%) | Multiple | Live Multi | Parallel | Par. Multi | Irrelevance | ID Exact (%) | Halluc (%) | Pair/Any Flip (%) | OOF ECE | Cov@<=5% (%) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ar_gbnf` | `bf16` | `none_bf16` | **64.92** | 72.92 | 43.65 | 87.50 | 58.21 | 96.67 | 95.17 | 0.00 | 15.41/23.32 | 0.3341 | 14.50 |
| `ar_gbnf_ptq_w4a16` | `ptq_w4a16` | `simulated_bf16_fake_quant` | **65.55** | 69.79 | 45.30 | 84.72 | 64.18 | 98.33 | 95.59 | 0.00 | 15.34/24.79 | 0.3243 | 11.13 |
| `ar_gbnf_qat_w4a16` | `qat_w4a16` | `simulated_bf16_fake_quant` | **57.56** | 57.29 | 33.15 | 81.94 | 59.70 | 100.00 | 87.82 | 0.00 | 15.27/23.11 | 0.4038 | 11.34 |
| `pointer_only` | `bf16` | `none_bf16` | **12.39** | 0.00 | 0.00 | 0.00 | 0.00 | 98.33 | 95.59 | 0.00 | 2.45/4.20 | 0.7953 | 0.00 |
| `psd_bf16` | `bf16` | `none_bf16` | **57.98** | 64.58 | 38.67 | 73.61 | 47.76 | 98.33 | 93.49 | 0.00 | 20.17/30.04 | 0.3434 | 0.00 |
| `psd_ptq_w4a16` | `ptq_w4a16` | `simulated_bf16_fake_quant` | **56.09** | 61.46 | 37.57 | 69.44 | 46.27 | 98.33 | 93.28 | 0.00 | 21.22/31.09 | 0.3600 | 0.00 |
| `psd_qat_w4a16` | `qat_w4a16` | `simulated_bf16_fake_quant` | **58.61** | 62.50 | 34.81 | 77.78 | 59.70 | 100.00 | 93.07 | 0.00 | 17.02/25.84 | 0.3409 | 0.63 |

**Key Official BFCL v4 Findings:**
- **4B Fair W4A16 QAT Head-to-Head:** `psd_qat_w4a16` achieves **`58.61%`**, beating fair full-param `ar_gbnf_qat_w4a16` (`57.56%`) by **`+1.05 pp`**. Under full-parameter W4A16 Self-OPD QAT, PSD improves `+0.63 pp` over BF16 (`57.98% -> 58.61%`) and recovers `+2.52 pp` over PTQ (`56.09%`), whereas AR+GBNF drops `-7.36 pp` (`64.92% -> 57.56%`).
- **0.3B Self-OPD QAT Recovery:** `psd_qat_w4a16` recovers **`+11.34 pp`** over `psd_ptq_w4a16` (`23.53% -> 34.87%`), nearly matching fair `ar_gbnf_qat_w4a16` (`35.71%`).

## 2. Clean Same-GPU MCP (`K=32`, `N=600` Test, Zero Split-Token Leakage)

### 2.1 Qwen3-4B MCP Full Head-to-Head Pair (`qwen3_4b_mcp_psd` + `qwen3_4b_mcp_ar_qat`)
- Wall times: PSD `14504.3s` (`38.64 CU`), Fair AR+GBNF QAT `10760.1s` (`28.66 CU`)

| Paradigm | Precision | Quant Backend | E2E Exact (%) | Tool ID Exact (%) | Arg EM (%) | Halluc (%) | Pair/Any Flip (%) | OOF ECE | Cov@<=5% (%) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `ar_gbnf` | `bf16` | `none_bf16` | **97.67** | 97.67 | 98.97 | 0.00 | 3.06/5.50 | 0.0138 | 100.00 |
| `ar_gbnf_ptq_w4a16` | `ptq_w4a16` | `simulated_bf16_fake_quant` | **96.83** | 97.17 | 98.21 | 0.00 | 3.61/6.17 | 0.0204 | 100.00 |
| `ar_gbnf_qat_w4a16` | `qat_w4a16` | `simulated_bf16_fake_quant` | **91.00** | 92.33 | 97.69 | 0.00 | 7.78/13.00 | 0.0124 | 95.67 |
| `pointer_only` | `bf16` | `none_bf16` | **32.00** | 97.00 | — | 0.00 | 3.67/6.67 | 0.6624 | 33.50 |
| `psd_bf16` | `bf16` | `none_bf16` | **95.83** | 97.00 | 98.21 | 0.00 | 3.17/6.17 | 0.0251 | 100.00 |
| `psd_ptq_w4a16` | `ptq_w4a16` | `simulated_bf16_fake_quant` | **96.17** | 97.33 | 97.69 | 0.00 | 3.78/7.33 | 0.0283 | 100.00 |
| `psd_qat_w4a16` | `qat_w4a16` | `simulated_bf16_fake_quant` | **97.17** | 98.33 | 95.64 | 0.00 | 2.17/3.67 | 0.0283 | 100.00 |

**Key 4B MCP Finding:** At fair full-parameter W4A16 QAT (`bf16_sr_full`), `psd_qat_w4a16` achieves **`97.17%`** E2E exactness — beating `ar_gbnf_qat_w4a16` (`91.00%`) by **`+6.17 pp`**. While PSD climbs `+1.34 pp` from BF16 (`95.83%`) -> PTQ (`96.17%`) -> QAT (`97.17%`), AR+GBNF degrades `-6.67 pp` (`97.67% -> 91.00%`).

### 2.2 MNN-Pocket-0.3B MCP PSD (`mnn_pocket_03b_mcp_psd`)
- Wall time: `5576.6s` (`14.86 CU`). Matching 0.3B AR QAT + GUI + A2/A3/A4 deferred to low-cost L4 follow-up under Coordinator Option A pivot.

| Paradigm | Precision | Quant Backend | E2E Exact (%) | Tool ID Exact (%) | Arg EM (%) | Halluc (%) | Pair/Any Flip (%) | OOF ECE | Cov@<=5% (%) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `pointer_only` | `bf16` | `none_bf16` | **29.50** | 89.33 | — | 0.00 | 5.89/10.00 | 0.5976 | 0.00 |
| `psd_bf16` | `bf16` | `none_bf16` | **77.67** | 87.67 | 74.10 | 0.00 | 10.39/16.50 | 0.1252 | 0.17 |
| `psd_ptq_w4a16` | `ptq_w4a16` | `simulated_bf16_fake_quant` | **70.33** | 82.50 | 67.95 | 0.00 | 13.50/22.33 | 0.1794 | 1.83 |
| `psd_qat_w4a16` | `qat_w4a16` | `simulated_bf16_fake_quant` | **64.00** | 75.83 | 55.38 | 0.00 | 10.50/18.17 | 0.2488 | 0.83 |

## 3. Synchronized 3-Slice Latency Breakdown (`exec_matched_catalog` vs `abstain_early_exit` vs `overall_natural`)

Every latency measurement below was captured on the identical `NVIDIA A100-SXM4-40GB` with outer `torch.cuda.synchronize()`, `gold_exec_fraction == 1.0`, `target_in_catalog_fraction == 1.0`, `cold_s1 >= prefill`, exact `e2e == s1 + s2` additivity, and `cold_stage2_p50_ms > 0` on all Stage-2 paradigms (`timing_invariants.passed == True` 100%).

| Task | Paradigm | Exec Gold/Pred | Prefill (ms) | Exec Cold S1 | Exec Cold S2 | Exec Cold E2E | Exec Warm E2E | Abstain Cold E2E | Abstain Warm E2E | Natural Cold E2E | Natural Warm E2E |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bfcl_03b` | `ar_gbnf` | `1.0/0.7188` | 46.34 | 47.42 | 1020.88 | 1067.96 | 1154.70 | 176.79 | 182.55 | 976.72 | 988.98 |
| `bfcl_03b` | `ar_gbnf_ptq_w4a16` | `1.0/0.7188` | 46.70 | 47.51 | 1003.17 | 1051.54 | 1051.56 | 176.08 | 181.53 | 1143.94 | 1149.37 |
| `bfcl_03b` | `ar_gbnf_qat_w4a16` | `1.0/0.6875` | 47.50 | 47.89 | 1105.99 | 1155.98 | 1161.85 | 177.08 | 182.87 | 872.99 | 875.12 |
| `bfcl_03b` | `pointer_only` | `1.0/0.7812` | 48.54 | 60.94 | 0.00 | 60.94 | 58.05 | 57.39 | 53.53 | 58.25 | 54.34 |
| `bfcl_03b` | `psd_bf16` | `1.0/0.8125` | 48.97 | 50.80 | 691.57 | 741.85 | 848.60 | 47.78 | 53.85 | 930.05 | 952.83 |
| `bfcl_03b` | `psd_ptq_w4a16` | `1.0/0.75` | 49.12 | 51.15 | 697.86 | 749.36 | 755.96 | 49.05 | 55.33 | 853.57 | 895.55 |
| `bfcl_03b` | `psd_qat_w4a16` | `1.0/0.875` | 50.07 | 51.58 | 908.77 | 960.31 | 961.68 | 48.82 | 55.46 | 973.42 | 1001.95 |
| `bfcl_4b` | `ar_gbnf` | `1.0/0.9688` | 64.65 | 65.48 | 1391.73 | 1457.12 | 1463.37 | 228.08 | 233.15 | 1624.78 | 1608.32 |
| `bfcl_4b` | `ar_gbnf_ptq_w4a16` | `1.0/0.9688` | 64.69 | 65.00 | 1457.62 | 1521.23 | 1518.69 | 226.43 | 232.78 | 1605.61 | 1611.33 |
| `bfcl_4b` | `ar_gbnf_qat_w4a16` | `1.0/0.9375` | 64.96 | 65.19 | 1403.18 | 1468.31 | 1459.11 | 229.65 | 235.81 | 1509.59 | 1474.91 |
| `bfcl_4b` | `pointer_only` | `1.0/1.0` | 59.71 | 78.31 | 0.00 | 78.31 | 69.99 | 70.66 | 67.76 | 70.23 | 68.14 |
| `bfcl_4b` | `psd_bf16` | `1.0/1.0` | 67.10 | 78.58 | 1363.43 | 1439.91 | 1426.91 | 60.76 | 68.52 | 1334.11 | 1342.24 |
| `bfcl_4b` | `psd_ptq_w4a16` | `1.0/1.0` | 66.96 | 79.15 | 1424.18 | 1501.11 | 1489.13 | 61.85 | 69.44 | 1307.07 | 1297.24 |
| `bfcl_4b` | `psd_qat_w4a16` | `1.0/1.0` | 67.08 | 79.25 | 1338.55 | 1423.10 | 1416.97 | 61.50 | 68.87 | 1371.11 | 1379.24 |
| `mcp_03b_psd` | `pointer_only` | `1.0/0.875` | 48.88 | 61.07 | 0.00 | 61.07 | 58.15 | 61.69 | 58.64 | 61.47 | 58.46 |
| `mcp_03b_psd` | `psd_bf16` | `1.0/0.875` | 49.39 | 50.83 | 864.73 | 915.60 | 958.94 | 51.59 | 57.77 | 586.06 | 593.48 |
| `mcp_03b_psd` | `psd_ptq_w4a16` | `1.0/0.8125` | 50.71 | 51.89 | 897.65 | 949.64 | 1049.11 | 52.51 | 58.50 | 597.56 | 702.46 |
| `mcp_03b_psd` | `psd_qat_w4a16` | `1.0/0.75` | 50.42 | 51.69 | 859.20 | 910.68 | 913.22 | 52.01 | 58.34 | 255.41 | 262.65 |
| `mcp_4b_psd` | `pointer_only` | `1.0/1.0` | 63.66 | 106.79 | 0.00 | 106.79 | 72.65 | 106.62 | 73.85 | 106.18 | 74.19 |
| `mcp_4b_psd` | `psd_bf16` | `1.0/1.0` | 72.41 | 98.48 | 1191.63 | 1286.04 | 1257.00 | 88.55 | 72.73 | 859.06 | 839.82 |
| `mcp_4b_psd` | `psd_ptq_w4a16` | `1.0/1.0` | 72.87 | 98.45 | 1191.57 | 1285.84 | 1273.24 | 88.47 | 74.50 | 874.50 | 856.12 |
| `mcp_4b_psd` | `psd_qat_w4a16` | `1.0/1.0` | 78.60 | 98.69 | 1223.46 | 1321.68 | 1291.38 | 88.57 | 74.29 | 888.24 | 867.81 |
| `mcp_4b_ar_qat` | `ar_gbnf` | `1.0/1.0` | 72.81 | 76.37 | 1390.17 | 1466.84 | 1469.72 | 235.32 | 238.51 | 1090.74 | 1080.79 |
| `mcp_4b_ar_qat` | `ar_gbnf_ptq_w4a16` | `1.0/1.0` | 72.61 | 75.99 | 1394.99 | 1470.95 | 1452.81 | 232.76 | 236.85 | 1071.83 | 1067.68 |
| `mcp_4b_ar_qat` | `ar_gbnf_qat_w4a16` | `1.0/1.0` | 72.97 | 76.33 | 1390.01 | 1466.55 | 1454.73 | 236.65 | 239.28 | 1421.64 | 1412.67 |

## 4. Audit Verification & Provenance Matrix

- **Quantization Provenance:** All `ptq_w4a16` and `qat_w4a16` CUDA entries explicitly tag `quantization_backend == "simulated_bf16_fake_quant"` (simulated group-64 affine fake quantization in BF16 compute; no native INT4 kernel claims on CUDA).
- **Audit Verification:** 5/5 pulled `results_summary.json` files + `official_bfcl_eval_parity.json` verified programmatically with **0 errors**:

| Artifact | Leakage Audit | Rendered Prompt Audit | Paradigms | Timing & Quant Invariants |
|---|---|---|---:|---|
| `experiments/phase4b_clean/official_bfcl/mnn_03b/results_summary.json` | `True` | `True` | 7 | `PASS` |
| `experiments/phase4b_clean/official_bfcl/qwen3_4b/results_summary.json` | `True` | `True` | 7 | `PASS` |
| `experiments/phase4b_clean/batch1_03b/mnn_pocket_03b_mcp_psd/results_summary.json` | `True` | `n/a_synthetic_mcp` | 4 | `PASS` |
| `experiments/phase4b_clean/batch2_4b/qwen3_4b_mcp_psd/results_summary.json` | `True` | `n/a_synthetic_mcp` | 4 | `PASS` |
| `experiments/phase4b_clean/batch2_4b/qwen3_4b_mcp_ar_qat/results_summary.json` | `True` | `n/a_synthetic_mcp` | 3 | `PASS` |

## 5. A100-40GB CU Accounting (`9.59 CU/hr`) & Deferred Follow-Up Scope

| Component | Wall Time | A100 CU (`9.59/hr`) | Notes |
|---|---:|---:|---|
| `bfcl_03b` (`mnn_pocket_03b_bfcl_official`) | `4.884 hr` (`17583s`) | `46.84` | Completed & pulled |
| `bfcl_4b` (`qwen3_4b_bfcl_official`) | `6.368 hr` (`22924s`) | `61.07` | Completed & pulled |
| `mcp_03b_psd` (`mnn_pocket_03b_mcp`) | `1.549 hr` (`5577s`) | `14.86` | Completed & pulled |
| `mcp_4b_psd` (`qwen3_4b_mcp`) | `4.029 hr` (`14504s`) | `38.64` | Completed & pulled |
| `mcp_4b_ar_qat` (`qwen3_4b_mcp_ar_qat`) | `2.989 hr` (`10760s`) | `28.66` | Completed & pulled |
| Bootstrap + 4B BFCL Stage-3B OOM retry + Option-A stop overhead | `3.474 hr` | `33.31` | Includes 3.10 hr first 4B BFCL attempt prior to `--micro-batch-size 2 --gradient-checkpointing` recovery |
| **Total Session (`2026-12-18 01:08:00 UTC` -> `2026-12-19 00:25:33 UTC`)** | **`23.293 hr`** | **`223.38 CU`** | **Under `228 CU` / `00:50 UTC` hard stop; VM left warm & idle** |

### Explicitly Deferred for Follow-Up Sessions (Option A Scope)
- 4B GUI K=36 pair (qwen3_4b_gui_psd, qwen3_4b_gui_ar_qat) — requires ~6.5-7.0 hr (~62-67 CU) in a follow-up A100/G4 session
- Remaining 0.3B Batch 1 tasks (12 tasks: mcp_ar, gui_psd, gui_ar, A2 x4, A3 x2, A4 x3) + fair 0.3B MCP/GUI AR QAT — recommended for low-cost L4 (2.73 CU/hr) follow-up session


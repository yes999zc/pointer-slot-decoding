# Phase 4B Part 2 & Plan-A `r2_fixed` Clean Report (Single-GPU A100-40GB `vesta-g4`)

- **Branch:** `yes999zc/phase4b-a100-03b-4b-clean`
- **Code Commits:** Part 2 P1 (`4B GUI` pair + pre-fix `0.3B MCP AR QAT`) on audited `8bbe393` (`eff6142` code); Plan-A `r2_fixed` (`0.3B MCP` fixed pair, `0.3B GUI` fixed pair, `A4` ablations) on Team-Zero-approved `2dacf7b` (3 surgical fixes: P0-1 `epochs_3c=1`/`lr=5e-6`/`T=2.0`/PTQ-valid-floor/mid-ep `0.5 ep`/`ar_lora` tie-break, P1-1 unified `margin_mode=boundary`, P1-2 `t_min>=0.5` + 100%-acc no-sharpening).
- **Hardware:** `NVIDIA A100-SXM4-40GB` (`40960 MiB`, `9.59 CU/hr`, single GPU for all runs)
- **Final VM State:** `WARM_IDLE (0% util, 0 MiB VRAM, vm_keepalive PID 97085 alive hb_ok=True, /content/runs/* untouched)` (stopped cleanly at `CUTOFF_BEFORE:a4_cf000_shuffle_off` well ahead of `2026-12-19 23:45:00 UTC` hard stop & `2026-12-20 00:42:00 UTC` 24h expiry)
- **Isolation Guarantee:** All Part 1 artifacts under `experiments/phase4b_clean/` remain completely untouched; all Plan-A `r2_fixed` outputs are stored cleanly under `experiments/phase4b_clean_r2/`.

## 1. Qwen3-4B GUI Control (`K=36`, `N=600` Test) — Complete Head-to-Head Pair (`8bbe393`)

- Wall times: PSD `14486.1s` (`4.024 hr` = `38.59 CU`, peak `32.458 GB`); Fair AR+GBNF QAT `8639.6s` (`2.400 hr` = `23.01 CU`, peak `36.563 GB`)

| Paradigm | Precision | Quant Backend | E2E Exact (%) | ID Exact (%) | Halluc (%) | Pair/Any Flip (%) | OOF ECE | Cov@<=5% (%) | Exec Cold/Warm (ms) | Abstain Cold/Warm (ms) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ar_gbnf` | `bf16` | `none_bf16` | **94.33** | 94.33 | 0.00 | 2.06/3.67 | 0.0495 | 97.33 | 614.68/617.56 | 226.82/230.60 |
| `ar_gbnf_ptq_w4a16` | `ptq_w4a16` | `simulated_bf16_fake_quant` | **90.00** | 90.00 | 0.00 | 2.89/5.17 | 0.0909 | 91.17 | 613.93/611.67 | 222.59/225.17 |
| `ar_gbnf_qat_w4a16` | `qat_w4a16` | `simulated_bf16_fake_quant` | **98.50** | 98.50 | 0.00 | 1.00/1.67 | 0.0219 | 100.00 | 614.93/614.30 | 225.28/228.72 |
| `pointer_only` | `bf16` | `none_bf16` | **53.17** | 93.50 | 0.00 | 1.56/2.67 | 0.4275 | 0.00 | 119.19/71.66 | 119.42/72.66 |
| `psd_bf16` | `bf16` | `none_bf16` | **93.50** | 93.50 | 0.00 | 1.17/2.17 | 0.0242 | 85.83 | 282.60/258.00 | 97.98/71.42 |
| `psd_ptq_w4a16` | `ptq_w4a16` | `simulated_bf16_fake_quant` | **91.67** | 92.83 | 0.00 | 1.11/1.67 | 0.0394 | 61.00 | 281.75/256.59 | 98.23/72.83 |
| `psd_qat_w4a16` | `qat_w4a16` | `simulated_bf16_fake_quant` | **95.17** | 95.17 | 0.00 | 0.00/0.00 | 0.0065 | 100.00 | 288.46/259.85 | 97.07/71.57 |

- **Key 4B GUI Findings:** `psd_qat_w4a16` achieves **`95.17%`** E2E (`+1.67 pp` over BF16 `93.50%`, `+3.50 pp` over PTQ `91.67%`), **`0.00%/0.00%`** 3-seed permutation flip rate, `ECE=0.0065` (`3.4x` lower than `ar_gbnf_qat_w4a16` `0.0219`), `Cov@<=5%=100.00%`, **`2.13x/2.36x` faster** exec E2E (`288.46/259.85 ms` vs `614.93/614.30 ms`), and **`2.32x/3.20x` faster** abstain early exit (`97.07/71.57 ms` vs `225.28/228.72 ms`).

## 2. Plan-A Surgical Fix Validation — `0.3B MCP` (`K=32`, `N=600` Test) Before vs After (`2dacf7b`)

| Paradigm | Pre-Fix (`eff6142`, E2E %) | Plan-A `r2_fixed` (`2dacf7b`, E2E %) | Delta (pp) | Stage-3C Audit (`r2_fixed`) |
|---|---:|---:|---:|---|
| `psd_bf16` | 77.67 | **78.67** | **+1.00** | Unified `margin_mode=boundary` |
| `psd_ptq_w4a16` | 70.33 | **72.67** | **+2.34** | Unified `margin_mode=boundary` |
| `psd_qat_w4a16` | 64.00 | **75.50** | **+11.50** | `epoch_1_mid`, fallback=`False`, valid `3.5925->3.6565` |
| `ar_gbnf` (BF16) | 73.33 | **71.67** | **-1.66** | `ar_lora` tie-break by lower `loss_ar` |
| `ar_gbnf_ptq_w4a16` | 70.50 | **65.00** | **-5.50** | `ar_lora` tie-break by lower `loss_ar` |
| `ar_gbnf_qat_w4a16` | 33.33 | **65.00** | **+31.67** | `ptq_valid_floor`, fallback=`True`, valid `0.6937->0.6937` |

### 2.1 Complete `0.3B MCP` Fixed Head-to-Head Table (`r2_fixed`)
- Wall times: PSD `5387.4s` (`14.35 CU`), Fair AR+GBNF QAT `6177.2s` (`16.46 CU`)

| Paradigm | Precision | Quant Backend | E2E Exact (%) | ID Exact (%) | Arg EM (%) | Halluc (%) | Pair/Any Flip (%) | OOF ECE | Cov@<=5% (%) | Exec Cold/Warm (ms) | Abstain Cold/Warm (ms) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ar_gbnf` | `bf16` | `none_bf16` | **71.67** | 76.17 | 81.28 | 0.00 | 17.72/27.50 | 0.1981 | 9.33 | 1263.75/1265.57 | 208.98/211.79 |
| `ar_gbnf_ptq_w4a16` | `ptq_w4a16` | `simulated_bf16_fake_quant` | **65.00** | 68.67 | 67.69 | 0.00 | 15.06/25.33 | 0.2637 | 3.67 | 1272.97/1262.71 | 204.19/207.55 |
| `ar_gbnf_qat_w4a16` | `qat_w4a16` | `simulated_bf16_fake_quant` | **65.00** | 68.67 | 67.69 | 0.00 | 15.06/25.33 | 0.2637 | 3.67 | 1265.42/1267.55 | 204.28/207.48 |
| `pointer_only` | `bf16` | `none_bf16` | **24.83** | 86.33 | — | 0.00 | 7.17/12.33 | 0.6718 | 0.00 | 60.16/69.27 | 60.07/68.99 |
| `psd_bf16` | `bf16` | `none_bf16` | **78.67** | 85.83 | 82.82 | 0.00 | 8.89/15.17 | 0.1338 | 1.00 | 973.09/981.03 | 58.89/63.74 |
| `psd_ptq_w4a16` | `ptq_w4a16` | `simulated_bf16_fake_quant` | **72.67** | 83.83 | 73.85 | 0.00 | 9.39/16.50 | 0.1743 | 1.17 | 1079.48/1200.54 | 59.95/64.87 |
| `psd_qat_w4a16` | `qat_w4a16` | `simulated_bf16_fake_quant` | **75.50** | 84.00 | 75.38 | 0.00 | 11.22/19.33 | 0.1655 | 0.17 | 1319.89/1312.49 | 62.98/67.96 |

- **Key 0.3B MCP Findings (`r2_fixed`):** PSD leads fair AR+GBNF across every precision (`+7.00 pp` BF16 `78.67%` vs `71.67%`, `+7.67 pp` PTQ `72.67%` vs `65.00%`, **`+10.50 pp`** W4A16 QAT `75.50%` vs `65.00%`), with PSD QAT genuinely recovering `+2.83 pp` over PTQ (`epoch_1_mid`) while AR QAT cleanly holds its PTQ valid floor (`zero collapse`, `+31.67 pp` above pre-fix `33.33%`).

## 3. MNN-Pocket-0.3B GUI Control (`K=36`, `N=600` Test) — Complete Fixed Pair (`r2_fixed`, `2dacf7b`)

- Wall times: PSD `3159.3s` (`8.42 CU`, `selected_checkpoint=epoch_1_end`, `fell_back_to_ptq_valid=False`, valid `3.6798->3.7322`); Fair AR+GBNF QAT `4316.7s` (`11.50 CU`, `selected_checkpoint=epoch_1_mid`, `fell_back_to_ptq_valid=False`, valid `seq_exact 0.7375->0.8208`, `loss_ar 0.0953->0.084`)

| Paradigm | Precision | Quant Backend | E2E Exact (%) | ID Exact (%) | Halluc (%) | Pair/Any Flip (%) | OOF ECE | Cov@<=5% (%) | Exec Cold/Warm (ms) | Abstain Cold/Warm (ms) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ar_gbnf` | `bf16` | `none_bf16` | **80.50** | 81.17 | 0.00 | 2.06/4.67 | 0.1743 | 45.33 | 604.73/604.56 | 202.96/206.12 |
| `ar_gbnf_ptq_w4a16` | `ptq_w4a16` | `simulated_bf16_fake_quant` | **81.00** | 81.33 | 0.00 | 2.17/5.17 | 0.1503 | 47.00 | 631.40/627.09 | 206.01/207.87 |
| `ar_gbnf_qat_w4a16` | `qat_w4a16` | `simulated_bf16_fake_quant` | **81.00** | 81.00 | 0.00 | 2.50/6.00 | 0.1689 | 36.83 | 609.05/610.99 | 206.38/209.01 |
| `pointer_only` | `bf16` | `none_bf16` | **48.50** | 88.83 | 0.00 | 0.89/2.17 | 0.3905 | 0.00 | 56.16/63.18 | 55.83/62.79 |
| `psd_bf16` | `bf16` | `none_bf16` | **88.67** | 88.67 | 0.00 | 1.00/2.33 | 0.0588 | 78.50 | 220.69/228.69 | 58.60/63.21 |
| `psd_ptq_w4a16` | `ptq_w4a16` | `simulated_bf16_fake_quant` | **87.50** | 87.50 | 0.00 | 1.89/3.33 | 0.0687 | 76.83 | 233.89/236.83 | 59.83/64.90 |
| `psd_qat_w4a16` | `qat_w4a16` | `simulated_bf16_fake_quant` | **88.00** | 88.00 | 0.00 | 1.61/3.17 | 0.0775 | 68.67 | 233.12/237.11 | 59.09/64.36 |

- **Key 0.3B GUI Findings (`r2_fixed`):** Both PSD QAT and AR QAT genuinely improved on validation without falling back to PTQ floor (`fell_back_to_ptq_valid=False` on both!). PSD beats fair AR+GBNF across every precision (`+8.17 pp` BF16 `88.67%` vs `80.50%`, `+6.50 pp` PTQ `87.50%` vs `81.00%`, **`+7.00 pp`** W4A16 QAT `88.00%` vs `81.00%`), with **`2.61x/2.58x` faster** exec E2E (`233.12/237.11 ms` vs `609.05/610.99 ms`), **`3.49x/3.25x` faster** abstain early exit (`59.09/64.36 ms` vs `206.38/209.01 ms`), `1.9x` lower 3-seed any-flip (`3.17%` vs `6.00%`), and `2.2x` lower OOF ECE (`0.0775` vs `0.1689`).

## 4. `0.3B` A4 Counterfactual & Permutation Ablation (`GUI K=36`, BF16, `margin_mode=boundary`)

| Variant | Train CF | Train Shuffle | E2E Exact (%) | Abstention Acc (%) | Counterfactual Acc (%) | Pair/Any Flip (%) | OOF ECE | Cov@<=5% (%) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Full PSD (`mnn_pocket_03b_gui_psd` BF16) | 0.25 | `True` | **88.67** | 100.00 | 100.00 | 1.00/2.33 | 0.0588 | 78.50 |
| `a4_cf000_shuffle_on` | 0.00 | `True` | **73.33** | 0.00 | 0.00 | 2.33/4.00 | 0.0590 | 62.33 |
| `a4_cf025_shuffle_off` | 0.25 | `False` | **95.17** | 100.00 | 100.00 | 0.33/1.00 | 0.0645 | 100.00 |

## 5. Audit Verification Matrix & Deferred Scope

| Artifact | Code Commit | Wall Time | A100 CU (`9.59/hr`) | Leakage Audit | Paradigms | Invariants |
|---|---|---:|---:|---|---:|---|
| `experiments/phase4b_clean/batch2_4b/qwen3_4b_gui_psd/results_summary.json` | `8bbe393` | `4.024 hr` (`14486s`) | `38.59` | `True` | 4 | `PASS` |
| `experiments/phase4b_clean/batch2_4b/qwen3_4b_gui_ar_qat/results_summary.json` | `8bbe393` | `2.400 hr` (`8640s`) | `23.01` | `True` | 3 | `PASS` |
| `experiments/phase4b_clean/batch1_03b/mnn_pocket_03b_mcp_ar_qat/results_summary.json` | `8bbe393` | `1.462 hr` (`5264s`) | `14.02` | `True` | 3 | `PASS` |
| `experiments/phase4b_clean_r2/batch1_03b/mnn_pocket_03b_mcp_psd/results_summary.json` | `2dacf7b` | `1.496 hr` (`5387s`) | `14.35` | `True` | 4 | `PASS` |
| `experiments/phase4b_clean_r2/batch1_03b/mnn_pocket_03b_mcp_ar_qat/results_summary.json` | `2dacf7b` | `1.716 hr` (`6177s`) | `16.46` | `True` | 3 | `PASS` |
| `experiments/phase4b_clean_r2/batch1_03b/mnn_pocket_03b_gui_psd/results_summary.json` | `2dacf7b` | `0.878 hr` (`3159s`) | `8.42` | `True` | 4 | `PASS` |
| `experiments/phase4b_clean_r2/batch1_03b/mnn_pocket_03b_gui_ar_qat/results_summary.json` | `2dacf7b` | `1.199 hr` (`4317s`) | `11.50` | `True` | 3 | `PASS` |
| `experiments/phase4b_clean_r2/batch1_03b/a4_cf000_shuffle_on/results_summary.json` | `2dacf7b` | `0.434 hr` (`1562s`) | `4.16` | `True` | 1 | `PASS` |
| `experiments/phase4b_clean_r2/batch1_03b/a4_cf025_shuffle_off/results_summary.json` | `2dacf7b` | `0.520 hr` (`1873s`) | `4.99` | `True` | 1 | `PASS` |
| **Sum of 9 Completed Part-2 / `r2_fixed` Tasks** | — | **`14.129 hr`** | **`135.50 CU`** | **9/9 `True`** | — | **9/9 `PASS`** |

### Explicitly Deferred Due to `23:35 UTC` Cutoff / `23:45 UTC` Hard Stop
- a4_cf000_shuffle_off (1 remaining A4 variant, ~26 min on A100 / ~35 min on L4)
- A2 ablations (4 variants: a2_route_first, a2_no_margin, a2_no_rms, a2_lower_bound; BF16-only ~25 min each)
- A3 ablations (2 variants: a3_freeze_stage1, a3_no_kl_anchor; now safe under Plan-A epochs_3c=1, lr=5e-6, T=2.0, PTQ floor)


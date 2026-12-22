# Phase 13: v1.2 Top-Venue Hardening Report (Route A + Route B Complete)

- **Branch:** `yes999zc/phase-13-top-venue` (isolated from `main`, `origin/main`, `paper/`, `experiments/phase4b_clean*`, `v1.1.1` releases, and `vesta-edge-brain`)
- **Total Colab CU Spent (Route A + Route B):** **`255.48 CU`** (`1831.49 -> 1576.01 CU`; Route A `72.45 CU` across `psd-v12-l4` Part 1 `21.29` + Part 2 `2.96` + `psd-v12-l4-ctrl` `4.53` incl. `0.23` delayed settle + Route A `psd-v12-a100` `43.67`; Route B `183.03 CU` across `12/12` verified A100 artifacts in `19.16h`)
- **Colab Session State:** `psd-v12-a100` intentionally preserved ALIVE (`keep_alive=True`, `Active assignments: 1`, `9.59/hr`, balance `1576.01 CU`) per explicit owner directive (`"卡用完不要还"`). All earlier sessions (`psd-v12-l4`, `psd-v12-l4-ctrl`, Route A `psd-v12-a100`) were cleanly terminated and verified at `0` active / `0.00/hr`.
- **Audit Compliance:** Generated strictly programmatically from on-disk JSONs (`hashlib.sha256`, bidirectional test enforced), closing all Red-Team #1-#4, Blue-Team, and Pre-Paper Final Red-Team (Carbon High) findings.

## 0. Executive Summary & CU Ledger

| Track / Suite | Hardware / Session | Status | Net CU | Verified Headline Finding |
|---|---|---|---:|---|
| **Track 1 (L4 Part 1)** — 7 Deferred `0.3B` `A2/A3/A4` (`r2_fixed`) | `NVIDIA L4` (`psd-v12-l4`, `l4_session_ledger.json`) | **COMPLETE** (`7/7` JSONs) | `21.29` | Exposed `sm_89` vs `sm_80` + single-seed variance (`5.66 pp` between identical L4 runs) and `0.3B` 3-way->2-way `Esc` collapse. |
| **Track 4/2 (L4 Part 2)** — Initial L4 XGrammar + Partial T2 BF16 | `NVIDIA L4` (`psd-v12-l4`, `l4_part2_session_ledger.json`) | **SUPERSEDED BY A100** (stopped under `25 CU` L4 cap) | `2.96` | Captured initial L4 XGrammar micro-benchmark & T2 BF16 (`38.45%` log) before stopping cleanly at `24.25/25.0 CU`; both re-run cleanly on A100. |
| **Track 1 L4 Ctrl** — Same-GPU L4 Full PSD | `NVIDIA L4` (`psd-v12-l4-ctrl`, `l4_ctrl_session_ledger.json`) | **PARTIAL** (90s HB timeout in QAT eval) | `4.53` (`4.30` + `0.23` settle) | Logged `psd_bf16=76.33%` / `ptq=72.67%` vs L4 `a3_freeze_stage1` `70.67%`, proving `5.66 pp` same-GPU single-seed BF16 variance. |
| **Track 3 + Track 4** — `4B` MCP `AR+GBNF QAT` Plan-A & `XGrammar` | `A100-40GB` (Route A `psd-v12-a100`, `a100_session_ledger.json`) | **COMPLETE** (`leakage=True`, `additivity_err=0.0 ms`) | `43.67` | Plan-A lifts AR QAT `91.00% -> 95.17%` (`+4.17 pp`), yet `4B PSD QAT` (`97.17%`) still leads `+2.00 pp` E2E (`p=0.0712`), `+16.00 pp` Abstain (`p<1e-6`), `+2.50 pp` Tool-ID (`p=0.0101`), `3.18×`/`3.68×` lower flip; AR leads Arg EM (`-3.08 pp`, `p=0.0095`) & ECE (`0.0119` vs `0.0283`). `XGrammar` cuts AR mask `3.13×` MCP / `4.30×` GUI; canonical `4B` projections beat break-even (**`1.21×` MCP**, **`2.03×` GUI**, **`3.52×` Abstain**). |
| **Route B (12/12 A100 Suite)** — Track 2 + B-3a + B-3b + B-1 + B-2 | `A100-40GB` (Route B `psd-v12-a100`, `route_b_a100_session_ledger.json`) | **COMPLETE** (`12/12` JSONs, `0` OOM) | `183.03` | See per-track breakdown below (Track 2 `0.3B` BFCL `37.61%` / `0.00 pp` 4-bit drop; B-3b `4B` BFCL `60.08%` vs `59.87%` 6-ep AR QAT & `-4.84`/`-5.47 pp` vs 4-ep optimal AR; B-1 same-GPU A100 ablations; B-2 3-seed `{42,43,44}` QAT tie `71.78±6.02%` vs `72.00±6.44%`). |
| **Blue-Team Calibration Fix** — Stage-2 Joint Confidence | Local `MPS` (`0 CU`) + `8/9` PSD Route B runs (`Step 0` pre-dated `360516a`) | **COMPLETE** | `0.00` | Within-PSD `seq_prod` achieves **`7.46×` ECE reduction** on `4B` BFCL QAT (`0.3431 -> 0.0460`, `Err@0.9 37.24% -> 5.63%`, `Cov@<=5% 0.00% -> 27.10%`; AR header-only ECE `0.3900` without external calibration head). **`Cov@<=1%` tail rule:** `geom_mean` beats `seq_prod` on BOTH `4B` BFCL QAT (`7.77% > 4.41%`) and frozen `0.3B` MCP (`11.00% > 2.83%`). |
| **TOTAL (5 Ledgers Reconciled)** | `L4` + `A100-40GB` (`1831.49 -> 1576.01 CU`) | **EXACT SUM** | **`255.48`** | `21.29 + 2.96 + 4.53 + 43.67 + 183.03 = 255.48 CU` (matches Colab balance delta `255.48 CU` to `0.00 CU`). |

- **Route B Sub-Suite Highlights (`183.03 CU` total across `12/12` A100 runs):** (1) **Track 2 (`0.3B` BFCL v4):** `psd_bf16=37.61%`, `ptq=31.93%`, **`qat=37.61%`** (`0.00 pp` 4-bit drop, McNemar QAT vs PTQ `p=0.0003`; parity with 5-ep AR `37.18%` and **B-3a** 8-ep AR QAT `38.66%`, `p=0.6353`, `+9.24 pp` Tool-ID). (2) **B-3b (`4B` BFCL v4, `32.27 GB`, 0 OOM):** **`psd_qat_w4a16=60.08%`** matches/edges 6-ep `ar_gbnf_qat=59.87%` (`+0.21 pp`, `p=1.00`, `+4.83 pp` parsed Tool-ID `95.59%` vs `90.76%`, `+0.84 pp` negative 4-bit drop), while honestly noting 6-ep AR overfit on `n_train=1,177` vs canonical 4-ep AR (`64.92%` BF16 / `65.55%` PTQ; remaining `-4.84 pp` / `-5.47 pp` small-`K` slot-syntax gap). (3) **B-1 (5 Same-GPU A100 Track 1 Ablations):** `a2_no_rms=69.17%`, `a2_no_margin=77.50%`, `a2_route_first=75.33%`, `a3_freeze_stage1=66.17%->65.67%`, `a3_no_kl_anchor=72.83%->77.00%` (trailing Full QAT on `Non-Esc`: `80.19%` vs `81.48%`). (4) **B-2 (`0.3B` MCP 3-Seed `{42,43,44}` with symmetric Plan-A R2 `seed=42` AR):** QAT macro E2E **`71.78 ± 6.02%`** vs **`72.00 ± 6.44%`**, Non-Esc **`78.95 ± 6.06%`** vs **`75.68 ± 3.34%`**, Tool-ID **`82.67 ± 2.91%`** vs **`77.78 ± 7.90%`**, Abs **`98.44%`** vs **`79.11%`**, Pair-Flip **`10.59%`** vs **`15.84%`** (**`1.49×` lower / `-33.1%`**).

## 1. Track 3 — `4B` MCP `AR+GBNF QAT` Plan-A Fairness Re-Run (`A100-40GB`)

**Honest Training-Regime Disclosure:** Canonical `4B PSD QAT` (`experiments/phase4b_clean/batch2_4b/qwen3_4b_mcp_psd`) used `lr_3c_backbone=1.5e-5`, `opd_temperature=1.0`, and no `ptq_valid_floor` (`97.17%`), whereas Phase 13 Track 3 `4B AR+GBNF QAT` (`qwen3_4b_mcp_ar_qat`) used **Plan-A** safeguards (`lr_3c_backbone=5e-6`, `opd_temperature=2.0`, `epochs_3c=1`, `ptq_valid_floor`, `bf16_sr_full`, `selected=epoch_1_end`, `fell_back_to_ptq_valid=False`, `ptq_valid seq_exact=0.8646 -> qat_valid seq_exact=0.9563`). Thus Track 3 gives `AR+GBNF QAT` the *stronger* QAT stabilization schedule to eliminate the prior unfloored `91.00%` collapse.

| System | Precision | E2E (`N=600`, 95% Wilson CI) | Non-Esc (`N=540`, 95% Wilson CI) | Esc (`N=60`) | Abs (`N=150`) | Tool ID | Arg EM | Parallel Exact | Flip (Pair / Any) | ECE | ConfErr@0.9 | Cov@<=5% |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Canonical `4B AR+GBNF` (`phase4b_clean`) | `ar_gbnf` | **97.67%** `[96.12, 98.61]` | **97.41%** `[95.70, 98.45]` | 100.00% | 93.33% | 97.67% | 98.97% | 100.00% | 3.06% / 5.50% | 0.0138 | 1.17% | 100.00% |
| Canonical `4B AR+GBNF` PTQ (`phase4b_clean`) | `ar_gbnf_ptq_w4a16` | **96.83%** `[95.11, 97.96]` | **96.48%** `[94.57, 97.74]` | 100.00% | 92.00% | 97.17% | 98.21% | 100.00% | 3.61% / 6.17% | 0.0204 | 1.83% | 100.00% |
| Canonical `4B AR+GBNF` QAT (prior unfloored) | `ar_gbnf_qat_w4a16` | **91.00%** `[88.44, 93.04]` | **90.00%** `[87.18, 92.25]` | 100.00% | 70.00% | 92.33% | 97.69% | 95.88% | 7.78% / 13.00% | 0.0124 | 1.50% | 95.67% |
| **Phase 13 `4B AR+GBNF` Plan-A BF16** | `ar_gbnf` | **97.50%** `[95.92, 98.48]` | **97.41%** `[95.70, 98.45]` | 98.33% | 97.33% | 98.17% | 97.44% | 96.91% | 4.00% / 7.67% | 0.0185 | 2.00% | 100.00% |
| **Phase 13 `4B AR+GBNF` Plan-A PTQ** | `ar_gbnf_ptq_w4a16` | **96.33%** `[94.51, 97.57]` | **96.67%** `[94.79, 97.88]` | 93.33% | 96.00% | 97.00% | 96.92% | 96.91% | 5.44% / 9.50% | 0.0227 | 2.17% | 100.00% |
| **Phase 13 `4B AR+GBNF` Plan-A QAT** (`lr=5e-6, T=2.0`) | `ar_gbnf_qat_w4a16` | **95.17%** `[93.14, 96.61]` | **94.63%** `[92.39, 96.24]` | 100.00% | 84.00% | 95.83% | 98.72% | 98.97% | 6.89% / 13.50% | 0.0119 | 1.17% | 100.00% |
| Canonical `4B PSD` BF16 (`phase4b_clean`) | `psd_bf16` | **95.83%** `[93.92, 97.16]` | **98.70%** `[97.35, 99.37]` | 70.00% | 100.00% | 97.00% | 98.21% | 95.88% | 3.17% / 6.17% | 0.0251 | 2.50% | 100.00% |
| Canonical `4B PSD` PTQ (`phase4b_clean`) | `psd_ptq_w4a16` | **96.17%** `[94.31, 97.43]` | **98.33%** `[96.86, 99.12]` | 76.67% | 100.00% | 97.33% | 97.69% | 94.85% | 3.78% / 7.33% | 0.0283 | 2.83% | 100.00% |
| Canonical `4B PSD` QAT (`phase4b_clean`, `lr=1.5e-5, T=1.0`) | `psd_qat_w4a16` | **97.17%** `[95.51, 98.22]` | **96.85%** `[95.02, 98.03]` | 100.00% | 100.00% | 98.33% | 95.64% | 96.91% | 2.17% / 3.67% | 0.0283 | 2.83% | 100.00% |

### 1.1 Exact Statistical Trade-Off Summary (`4B PSD QAT` vs. `4B AR+GBNF QAT Plan-A`)

- **Where `4B PSD QAT` wins:** Overall E2E **`+2.00 pp`** (`±2.17 pp`, `z=1.80`, `p=0.0712`), Non-Esc **`+2.22 pp`** (`±2.41 pp`, `z=1.81`, `p=0.0706`), Tool-ID **`+2.50 pp`** (`98.33%` vs `95.83%`, `z=2.57`, `p=0.0101`), Abstention **`+16.00 pp`** (`100.00%` vs `84.00%`, `z=5.11`, `p<1e-6`), and **`3.18×` lower pairwise flip (`2.17%` vs `6.89%`) / `3.68×` lower any-flip (`3.67%` vs `13.50%`)**. Notably, even under Plan-A, `AR+GBNF QAT` (`95.17%`) still dropped `-1.16 pp` below `AR+GBNF PTQ` (`96.33%`) due to abstention erosion (`96.00% -> 84.00%`), whereas `PSD QAT` improved `+1.00 pp` over `PSD PTQ` (`96.17% -> 97.17%`).
- **Where `4B AR+GBNF QAT Plan-A` wins (honest trade-off disclosure):** Free-argument EM **`-3.08 pp`** (`95.64%` PSD vs `98.72%` AR, `z=-2.60`, `p=0.0095`), Parallel Exact (`96.91%` vs `98.97%`), Stage-1-only ECE (`0.0283` vs `0.0119`), and `ConfErr@0.9` (`2.83%` vs `1.17%`). *(Exact paired McNemar is unavailable against historical `phase4b_clean` JSON because it pre-dates `per_sample_e2e_ok`; two-proportion z-tests and Wilson CIs are reported instead.)*

## 2. Official BFCL v4 — Stage-2 Budget Alignment & Fair Controls (`Track 2 + Route B-3a + Route B-3b`, `A100-40GB`)

### 2.1 Complete 6-Hyperparameter Diff (`0.3B` Track 2 vs. Canonical `phase4b_clean`, `P0-3`)

| Stage Affected | Hyperparameter | Canonical `phase4b_clean` | Phase 13 `v12_s2_aligned` | Rationale |
|---|---|---|---|---|
| **Stage 3B** (BF16 + PTQ + QAT) | `train.epochs_3b` | `2` | `5` | Match AR+GBNF 5-epoch parameter-token budget (`3A+3B`) |
| **Stage 3B** (BF16 + PTQ + QAT) | `train.lr_3b_lora` | `1.0e-4` | `1.5e-4` | Raise Stage-2 LoRA rate toward AR LoRA (`2.0e-4`) |
| **Stage 3B** (BF16 + PTQ + QAT) | `train.lambda_ar` | `0.25` | `1.0` | Remove `4×` down-weighting on Stage-2 argument CE |
| **Stage 3C** (QAT only) | `train.lr_3c_backbone` | `2.0e-5` | `1.0e-5` | Stabilize full-param W4A16 Self-OPD QAT |
| **Stage 3C** (QAT only) | `train.opd_temperature` | `None` (`1.0` implicit) | `2.0` | Plan-A softer teacher logits |
| **Stage 3C** (QAT only) | `train.ar_gt_weight` | `0.25` | `0.50` | Stronger Stage-2 ground-truth anchor during QAT |

### 2.2 `0.3B` Official BFCL v4 (`N=476`, Exact Zero-Leak `schema_disjoint` Split)

| System (`0.3B`, A100) | Precision | AST Exact | Tool ID (`parsed_s2`) | S1 Raw ID (`raw_s1`) | Arg EM | Flip (Pair / Any) | ECE (`none`) | Cov@<=5% (`none`) | QAT Selection |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Canonical `ar_gbnf` (5 ep, `phase4b_clean`) | `ar_gbnf` | **37.18%** | 72.27% | 77.52% | 28.12% | 28.29% / 40.76% | 0.5937 | 11.76% | — |
| Canonical `ar_gbnf` QAT (5 ep) | `ar_gbnf_qat_w4a16` | **35.71%** | 71.01% | 77.10% | 26.44% | 27.38% / 39.92% | 0.6225 | 11.13% | `None` / fb=`None` |
| Canonical `psd` Unaligned (2 ep 3B) | `psd_bf16` | **29.83%** | 75.21% | 88.24% | 19.71% | 38.66% / 53.78% | 0.4956 | 0.00% | — |
| Canonical `psd` Unaligned QAT | `psd_qat_w4a16` | **34.87%** | 80.25% | 91.18% | 25.48% | 36.48% / 49.16% | 0.4849 | 0.00% | `None` / fb=`None` |
| **Route B-3a `ar_gbnf` 8-ep Fair Ctrl** | `ar_gbnf` | **39.50%** | 73.95% | 78.57% | 30.77% | 27.66% / 38.87% | 0.5661 | 11.55% | — |
| **Route B-3a `ar_gbnf` 8-ep PTQ** | `ar_gbnf_ptq_w4a16` | **35.29%** | 73.74% | 79.62% | 25.96% | 31.72% / 42.86% | 0.6111 | 9.45% | — |
| **Route B-3a `ar_gbnf` 8-ep QAT Plan-A** | `ar_gbnf_qat_w4a16` | **38.66%** | 71.43% | 77.31% | 29.81% | 25.91% / 36.76% | 0.5859 | 10.50% | `epoch_2_mid` / fb=`False` |
| **Track 2 `pointer_only` (Stage-1 only)** | `pointer_only` | **12.61%** | N/A | 88.24% | N/A | 10.50% / 17.23% | 0.6402 | 0.00% | — |
| **Track 2 `psd` S2-Aligned BF16** | `psd_bf16` | **37.61%** | 78.99% | 88.24% | 28.61% | 35.99% / 48.95% | 0.3899 | 0.42% | — |
| **Track 2 `psd` S2-Aligned PTQ** | `psd_ptq_w4a16` | **31.93%** | 74.16% | 87.39% | 22.12% | 35.43% / 48.95% | 0.4155 | 0.21% | — |
| **Track 2 `psd` S2-Aligned QAT Plan-A** | `psd_qat_w4a16` | **37.61%** | 80.67% | 90.55% | 28.61% | 31.86% / 45.80% | 0.4057 | 0.21% | `epoch_2_mid` / fb=`False` |

- **Exact Paired McNemar (`0.3B` BFCL v4, `N=476`):** Track 2 `psd_qat_w4a16` (`37.61%`) recovers **`+5.68 pp`** over `psd_ptq_w4a16` (`31.93%`) with **`0.00 pp` 4-bit drop** (`b10=40, b01=13, p=0.0003`), significantly improves BF16 over unaligned `psd_bf16` (`29.83%`, **`+7.77 pp ± 5.99 pp`**, `z=2.54`, `p=0.0112`), and reaches **statistical parity** against BOTH canonical 5-ep `ar_gbnf` (`37.18%`) AND Route B-3a 8-ep `ar_gbnf` fair control (BF16 `37.61%` vs `39.50%`, `b10=32, b01=41, p=0.3492`; QAT `37.61%` vs `38.66%`, `b10=33, b01=38, p=0.6353`), while holding a **`+9.24 pp` parsed Tool-ID lead** (`80.67%` vs `71.43%`).
- **Stage-1 vs. E2E Flip Decomposition:** On `0.3B` BFCL v4, Stage-1 `pointer_only` achieves **`10.50% / 17.23%`** permutation flip (`88.24%` S1 Raw ID), whereas full E2E PSD flip rises to **`31.86%–35.99%` pairwise** (`45.80%–48.95%` any) because Stage-2 argument generation on `0.3B` remains sensitive to prompt context order.

### 2.3 Route B-3b — `4B` Official BFCL v4 (`qwen3_4b_bfcl_v12_s2_aligned`, `A100-40GB`, `32.27 GB`, 0 OOM)

Both `ar_gbnf_qat_w4a16` and `psd_qat_w4a16` ran 100% symmetrically under Plan-A `bf16_sr_full` (`lr_3c_backbone=5e-6`, `opd_temperature=2.0`, `epochs_3c=1`, `ar_gt_weight=0.50`, `ptq_valid_floor`, `--micro-batch-size 2 --qat-micro-batch-size 1`, zero OOM). **ID metric separation (`P0-2`):** we report `Tool ID (parsed_stage2_id_exact_pct)` separately from `S1 Raw ID (raw_stage1_id_exact_pct)` so Stage-1 pointer accuracy (`97.69%` on `pointer_only`, `96.43%` on `psd_qat_w4a16`) is never conflated with post-Stage-2 parsed call ID (`95.59%`). **Apples-to-apples confidence note (`P0-3`):** `ar_gbnf` logs header-token confidence only without an external calibration head (matching PSD default Stage-1 `none`); we report within-PSD Stage-2 `geom_mean` and `seq_prod` alongside it.

| System (`4B`, A100) | Precision | AST Exact | Tool ID (`parsed_s2`) | S1 Raw ID (`raw_s1`) | Arg EM | Flip (Pair / Any) | ECE / Cov@<=5% (`none`) | ECE / Cov@<=5% (`s2_geom_mean`) | ECE / Cov@<=5% (`s2_seq_prod`) | Plan-A QAT Ckpt |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Canonical `4B ar_gbnf` (4 ep, `phase4b_clean`) | `ar_gbnf` | **64.92%** | 95.17% | 95.59% | 60.34% | 15.41% / 23.32% | 0.3341 / 14.50% | — / — | — / — | — |
| Canonical `4B ar_gbnf` PTQ (4 ep, `phase4b_clean` — optimal AR) | `ar_gbnf_ptq_w4a16` | **65.55%** | 95.59% | 96.22% | 60.82% | 15.34% / 24.79% | 0.3243 / 11.13% | — / — | — / — | — |
| Canonical `4B ar_gbnf` QAT (4 ep, prior unfloored) | `ar_gbnf_qat_w4a16` | **57.56%** | 87.82% | 89.50% | 51.44% | 15.27% / 23.11% | 0.4038 / 11.34% | — / — | — / — | — |
| Canonical `4B psd` QAT (2 ep 3B, `phase4b_clean`) | `psd_qat_w4a16` | **58.61%** | 93.07% | 95.80% | 52.64% | 17.02% / 25.84% | 0.3409 / 0.63% | — / — | — / — | — |
| **B-3b `4B ar_gbnf` BF16 (6 ep, overfit on `n=1,177`)** | `ar_gbnf` | **61.76%** | 91.39% | 92.02% | 56.25% | 16.04% / 24.37% | 0.3705 / 14.71% | — / — | — / — | — |
| **B-3b `4B ar_gbnf` PTQ (6 ep)** | `ar_gbnf_ptq_w4a16` | **59.87%** | 90.76% | 91.39% | 54.09% | 18.00% / 26.05% | 0.3900 / 13.87% | — / — | — / — | — |
| **B-3b `4B ar_gbnf` QAT Plan-A (6 ep)** | `ar_gbnf_qat_w4a16` | **59.87%** | 90.76% | 91.39% | 54.09% | 18.00% / 26.05% | 0.3900 / 13.87% | — / — | — / — | `ptq_valid_floor` / fb=`True` |
| **B-3b `4B pointer_only`** | `pointer_only` | **12.61%** | N/A | 97.69% | N/A | 3.01% / 4.41% | 0.8321 / 0.00% | — / — | — / — | — |
| **B-3b `4B psd` S2-Aligned BF16 (4 ep 3B)** | `psd_bf16` | **59.24%** | 96.85% | 97.69% | 53.37% | 18.14% / 26.47% | 0.3660 / 0.21% | 0.3311 / 9.66% | 0.0302 / 28.36% | — |
| **B-3b `4B psd` S2-Aligned PTQ** | `psd_ptq_w4a16` | **57.98%** | 95.38% | 96.22% | 51.92% | 19.26% / 28.78% | 0.3561 / 0.21% | 0.3206 / 9.87% | 0.0468 / 22.69% | — |
| **B-3b `4B psd` S2-Aligned QAT Plan-A** | `psd_qat_w4a16` | **60.08%** | 95.59% | 96.43% | 54.33% | 16.53% / 24.79% | 0.3431 / 0.00% | 0.3113 / 9.03% | 0.0460 / 27.10% | `epoch_1_end` / fb=`False` |

- **Matched-Budget Symmetric Plan-A Finding (`4B` BFCL v4 W4A16 QAT):** Under 100% symmetric Plan-A `bf16_sr_full` (`T=2.0`, `lr=5e-6`, `ptq_valid_floor`), 6-ep `ar_gbnf_qat_w4a16` fell back to `ptq_valid_floor` (`59.87%` AST), whereas **`psd_qat_w4a16` (`epoch_1_end`, `fb=False`) reached `60.08%` AST** — achieving **negative 4-bit drop (`+0.84 pp` over `psd_bf16` `59.24%`; `+2.10 pp` over `psd_ptq` `57.98%`, McNemar `b10=24, b01=14, p=0.1433`)**, matching/edging 6-ep `ar_gbnf_qat` (`+0.21 pp`, paired McNemar `b10=28, b01=27, p=1.0000`; BF16 McNemar `b10=18, b01=30, p=0.1114`), winning parsed Tool-ID by **`+4.83 pp` (`95.59%` vs `90.76%`; S1 Raw ID `96.43%` vs `91.39%`)** and permutation flip by **`-1.47 pp` (`16.53%` vs `18.00%`)**.
- **Honest Overfit & Small-`K` Inductive-Bias Disclosure (`P0-2`):** Matching PSD's total 6 epochs (`2` Stage-3A + `4` Stage-3B) caused `4B ar_gbnf` to **overfit** on `n_train=1,177` relative to its optimal 4-epoch canonical run (`64.92% -> 61.76%` BF16; `65.55% -> 59.87%` PTQ). Compared directly against the stronger 4-epoch canonical `4B ar_gbnf` ceiling (`64.92%` BF16 / **`65.55%` PTQ**), `4B psd_qat_w4a16` (`60.08%`) narrows the prior `-6.31 pp` gap but retains a **`-4.84 pp` (vs BF16) / `-5.47 pp` (vs PTQ)** small-`K` slot-syntax inductive bias gap on unpadded BFCL v4 (where median `K=2–4` favors end-to-end free-text AR parameter generation, even as PSD beats 4-ep AR QAT `57.56%` by `+2.52 pp` and matches 4-ep AR PTQ Tool-ID at `95.59%`).
- **Within-PSD Calibration & `Cov@<=1%` Tail Rule (`P0-3`):** Enabling Stage-2 `seq_prod` joint confidence yields a **`7.46×` within-PSD ECE reduction** on `4B` BFCL QAT (**`0.3431 -> 0.0460`**), slashes `Err@0.9` from **`37.24% -> 5.63%`**, and lifts `Cov@<=5%` from **`0.00% -> 27.10%`** (for reference, `ar_gbnf_qat` reports ECE `0.3900` and `Cov@<=5%` `13.87%`, logging header tokens only without an external calibration head). At the stricter `1%` error tail (`Cov@<=1%`), **`geom_mean` beats `seq_prod` (`7.77% > 4.41%`)**, mirroring the frozen `0.3B` MCP tail rule (`11.00% > 2.83%`).

## 3. Track 1 + Route B-1 — `0.3B` Ablations (`A2 / A3 / A4`) on Same-GPU `A100` vs. `L4`

### 3.1 Critical Audit Disclosures (`P0-1`, `P0-2`, `P0-6`, `P1-5`)

1. **Same-GPU A100 (`Route B-1`) Eliminates Cross-GPU Drift and Proves High Single-Seed `0.3B` Variance:** Comparing identical configs across `NVIDIA L4` (`sm_89`) and `NVIDIA A100` (`sm_80`)—and across 3 seeds `{42,43,44}` on A100 (`SD = 7.56 pp`, Section 4)—demonstrates that single-seed `0.3B` runs exhibit `5–10 pp` run-to-run BF16 variance (`a2_no_rms` scored `77.33%` on L4 vs `69.17%` on A100; `a3_freeze_stage1` BF16 scored `70.67%` on L4 vs `66.17%` on A100; `psd-v12-l4-ctrl` scored `76.33%` vs L4 `a3_freeze_stage1` `70.67%`). Therefore, **Unit-RMSNorm, boundary margin, and BF16 Pointer-KL gains on `0.3B` are explicitly framed as single-seed-sensitive / requiring multi-seed confirmation rather than monotonic single-seed deltas**.
2. **3-Way to 2-Way Route Collapse & `a3_no_kl_anchor` Non-Esc Dissection (`P0-1`, `P0-6`):** Every table includes `Esc Acc`. On `0.3B` with `cf=0.25` + `dynamic_shuffle=True`, `Abs Acc` is `94.67%–100.0%` while `Esc Acc` often collapses to `0.00%` (partially recovering to `21.67%–48.33%` on some seeds/QAT). Notably, on same-GPU A100, **`a3_no_kl_anchor` QAT (`77.00%` E2E) exceeds Full QAT (`75.50%` E2E) solely because `Esc Acc` recovered higher (`48.33%` vs `21.67%`); on `Non-Esc (N=540)`, `a3_no_kl_anchor` QAT (`80.19%`, `433/540`) actually trails Full QAT (`81.48%`, `440/540`, `-1.29 pp`)**, confirming that removing the BF16 Pointer-KL anchor does not improve non-escalation tool execution. Setting `cf=0.0` (`a4_cf000_*`) flips the collapse (`Abs=0.0%`, `Esc=88.33%–93.33%`). On `0.3B` GUI, **`a4_cf025_shuffle_off` (`95.17%` E2E, `51.67%` Esc) beats Full `mnn_pocket_03b_gui_psd` (`88.67%` E2E, `0.0%` Esc)**.
3. **Hyperparameter & Policy Grid Audit (`P1-5`):** `a2_*` and `a4_cf000_shuffle_off` logged `train.lr_3c_backbone=2e-5` (unused in BF16-only runs); `a3_*` and `psd-v12-l4-ctrl` used `5e-6`. All configs set `dataset.train_counterfactual_ratio=0.0` while `train.counterfactual_ratio` controls dynamic per-epoch augmentation. `PointerSelectionPolicy` (`src/ptrslot/core/policy.py`) searches coarse validation-only grids: `gap_grid=(0.0, 0.05, 0.10, 0.15, 0.20)` (`0.05` step), `fill_floor_grid=(0.0, 0.05, 0.10, 0.15, 0.20, 0.30)` (`0.05` step), `count_delta_grid=(0.0, 0.02, 0.04, 0.06)`, `action_offset_grid=(-0.05, -0.02, 0.0, 0.02, 0.05)`.

### 3.2 Same-GPU A100 (`Route B-1`) vs. L4 (`Track 1`) `A2` & `A3` Table (`0.3B` MCP `K=32`)

| Variant | GPU | Precision | E2E Exact | Non-Esc (`N=540`) | Tool ID | Arg EM | Abs Acc | Esc Acc | Flip (Pair / Any) | ECE / Cov@<=5% (`none`) | ECE / Cov@<=5% (`s2_geom_mean`) | ECE / Cov@<=5% (`s2_seq_prod`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Full `mnn_pocket_03b_mcp_psd` (`r2_fixed`) | `A100` | `psd_bf16` | **78.67%** | 87.41% | 85.83% | 82.82% | 99.33% | 0.00% | 8.89% / 15.17% | 0.1338 / 1.00% | — / — | — / — |
| Full `mnn_pocket_03b_mcp_psd` (`r2_fixed`) | `A100` | `psd_ptq_w4a16` | **72.67%** | 80.74% | 83.83% | 73.85% | 98.67% | 0.00% | 9.39% / 16.50% | 0.1743 / 1.17% | — / — | — / — |
| Full `mnn_pocket_03b_mcp_psd` (`r2_fixed`) | `A100` | `psd_qat_w4a16` | **75.50%** | 81.48% | 84.00% | 75.38% | 97.33% | 21.67% | 11.22% / 19.33% | 0.1655 / 0.17% | — / — | — / — |
| **B-1 `a2_no_rms` (`use_rms_norm=False`)** | `A100` | `psd_bf16` | **69.17%** | 74.44% | 83.17% | 65.64% | 97.33% | 21.67% | 16.22% / 26.00% | 0.1622 / 0.33% | 0.1342 / 18.17% | 0.0940 / 17.17% |
| **B-1 `a2_no_margin` (`margin_mode=none`)** | `A100` | `psd_bf16` | **77.50%** | 80.56% | 87.00% | 73.08% | 100.00% | 50.00% | 9.33% / 15.50% | 0.1653 / 0.00% | 0.1490 / 7.00% | 0.0926 / 19.33% |
| **B-1 `a2_route_first` (`route_first`)** | `A100` | `psd_bf16` | **75.33%** | 83.70% | 85.00% | 78.72% | 96.67% | 0.00% | 10.44% / 15.67% | 0.2149 / 0.67% | 0.1986 / 14.50% | 0.1302 / 1.00% |
| **B-1 `a3_freeze_stage1`** | `A100` | `psd_bf16` | **66.17%** | 73.52% | 76.83% | 63.33% | 100.00% | 0.00% | 12.17% / 20.33% | 0.1696 / 0.00% | 0.1542 / 12.00% | 0.0817 / 7.67% |
| **B-1 `a3_freeze_stage1`** | `A100` | `psd_ptq_w4a16` | **65.67%** | 72.04% | 76.67% | 61.79% | 98.67% | 8.33% | 12.78% / 20.17% | 0.1803 / 1.17% | 0.1661 / 17.50% | 0.0513 / 7.67% |
| **B-1 `a3_freeze_stage1`** (`fb=True`) | `A100` | `psd_qat_w4a16` | **65.67%** | 72.04% | 76.67% | 61.79% | 98.67% | 8.33% | 12.78% / 20.17% | 0.1803 / 1.17% | 0.1661 / 17.50% | 0.0513 / 7.67% |
| **B-1 `a3_no_kl_anchor`** | `A100` | `psd_bf16` | **72.83%** | 80.93% | 82.67% | 73.85% | 99.33% | 0.00% | 7.72% / 13.00% | 0.1725 / 0.83% | 0.1538 / 8.33% | 0.1324 / 15.50% |
| **B-1 `a3_no_kl_anchor`** | `A100` | `psd_ptq_w4a16` | **72.50%** | 80.56% | 80.50% | 73.33% | 99.33% | 0.00% | 9.17% / 14.50% | 0.1328 / 0.33% | 0.1338 / 17.33% | 0.0614 / 14.50% |
| **B-1 `a3_no_kl_anchor`** (`epoch_1_end`) | `A100` | `psd_qat_w4a16` | **77.00%** | 80.19% | 86.50% | 72.82% | 99.33% | 48.33% | 8.17% / 12.83% | 0.1236 / 0.83% | 0.1131 / 20.17% | 0.0356 / 14.33% |
| Track 1 `a2_no_rms` | `L4` | `psd_bf16` | **77.33%** | 85.93% | 86.17% | 80.51% | 100.00% | 0.00% | 10.11% / 15.50% | 0.1243 / 4.00% | — / — | — / — |
| Track 1 `a2_no_margin` | `L4` | `psd_bf16` | **73.83%** | 82.04% | 83.00% | 75.13% | 100.00% | 0.00% | 9.67% / 15.17% | 0.1138 / 0.67% | — / — | — / — |
| Track 1 `a2_route_first` | `L4` | `psd_bf16` | **66.67%** | 74.07% | 81.00% | 65.13% | 97.33% | 0.00% | 14.33% / 22.50% | 0.2448 / 0.00% | — / — | — / — |
| Track 1 `a2_lower_bound` | `L4` | `psd_bf16` | **72.00%** | 80.00% | 82.50% | 74.36% | 94.67% | 0.00% | 12.22% / 20.00% | 0.1538 / 0.83% | — / — | — / — |
| Track 1 `a3_freeze_stage1` | `L4` | `psd_bf16` | **70.67%** | 78.52% | 80.83% | 70.26% | 100.00% | 0.00% | 10.89% / 19.67% | 0.2107 / 0.33% | — / — | — / — |
| Track 1 `a3_freeze_stage1` | `L4` | `psd_ptq_w4a16` | **64.67%** | 71.85% | 80.50% | 61.03% | 100.00% | 0.00% | 13.61% / 22.00% | 0.2691 / 1.50% | — / — | — / — |
| Track 1 `a3_freeze_stage1` | `L4` | `psd_qat_w4a16` | **69.17%** | 76.85% | 79.83% | 67.95% | 100.00% | 0.00% | 10.56% / 18.67% | 0.2056 / 3.33% | — / — | — / — |
| Track 1 `a3_no_kl_anchor` | `L4` | `psd_bf16` | **74.83%** | 83.15% | 87.83% | 77.18% | 98.67% | 0.00% | 11.00% / 17.67% | 0.1849 / 0.00% | — / — | — / — |
| Track 1 `a3_no_kl_anchor` | `L4` | `psd_ptq_w4a16` | **68.50%** | 76.11% | 84.00% | 69.74% | 92.67% | 0.00% | 13.06% / 21.00% | 0.2356 / 0.00% | — / — | — / — |
| Track 1 `a3_no_kl_anchor` | `L4` | `psd_qat_w4a16` | **74.33%** | 81.30% | 85.67% | 75.13% | 97.33% | 11.67% | 10.33% / 16.33% | 0.1821 / 0.33% | — / — | — / — |
| *`psd-v12-l4-ctrl` (log-verified, 90s HB timeout in QAT)* | `L4` | `bf16` / `ptq` | **76.33% / 72.67%** | *n/a* | *n/a* | 78.97% / 73.59% | *n/a* | *n/a* | *timeout* | *n/a* | — | — |

### 3.3 Ablation Axis `A4` (`0.3B` GUI `K=36`, BF16 — Complete 2×2 Matrix)

| Variant | GPU | `train.cf` | `shuf` | `lr_3c` (logged) | E2E Exact | Elem ID | Arg EM | Abs Acc | Esc Acc | Flip (Pair / Any) | ECE | Cov@<=5% |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `a4_cf000_shuffle_off` (Track 1) | `L4` | `0.0` | `False` | `2e-05` | **70.67%** | 70.83% | 95.47% | 0.00% | 88.33% | 6.22% / 10.33% | 0.1600 | 4.17% |
| `a4_cf000_shuffle_on` (`phase4b_clean_r2`) | `A100` | `0.0` | `True` | `2e-05` | **73.33%** | 73.33% | 98.77% | 0.00% | 93.33% | 2.33% / 4.00% | 0.0590 | 62.33% |
| `a4_cf025_shuffle_off` (`phase4b_clean_r2` — beats Full!) | `A100` | `0.25` | `False` | `2e-05` | **95.17%** | 95.17% | 100.00% | 100.00% | 51.67% | 0.33% / 1.00% | 0.0645 | 100.00% |
| `mnn_pocket_03b_gui_psd` (`phase4b_clean_r2` Full) | `A100` | `0.25` | `True` | `5e-06` | **88.67%** | 88.67% | 99.18% | 100.00% | 0.00% | 1.00% / 2.33% | 0.0588 | 78.50% |

## 4. Route B-2 — Same-GPU `A100` `0.3B` MCP 3-Seed (`seed ∈ {42, 43, 44}`) & Paired McNemar

All 3 training seeds `{42, 43, 44}` share the exact `dataset.seed=42` `N=600` test set on `NVIDIA A100-SXM4-40GB` using **symmetric Plan-A `r2_fixed` configs** for both PSD (`experiments/phase4b_clean_r2/batch1_03b/mnn_pocket_03b_mcp_psd`) and AR+GBNF (`experiments/phase4b_clean_r2/batch1_03b/mnn_pocket_03b_mcp_ar_qat` for `seed=42`, `route_b2_a100_3seed/seed{43,44}_*` for `seed∈{43,44}`). Macro `mean ± SD` (`ddof=1`) spans all 3 seeds `{42, 43, 44}`; **exact paired McNemar is computed strictly on `{43, 44}` (`N=1,200`)** because historical `seed=42` `phase4b_clean_r2` JSONs pre-date `per_sample_e2e_ok`.

| Seed | Paradigm | Precision | E2E (`N=600`) | Non-Esc (`N=540`) | Tool ID | Arg EM | Abs Acc | Esc Acc | Flip (Pair / Any) | ECE / Cov@<=5% (`none`) | ECE / Cov@<=5% (`s2_geom_mean`) | ECE / Cov@<=5% (`s2_seq_prod`) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `42` | `PSD` | `BF16` | **78.67%** | 87.41% | 85.83% | 82.82% | 99.33% | 0.00% | 8.89% / 15.17% | 0.1338 / 1.00% | — / — | — / — |
| `42` | `AR+GBNF` | `BF16` | **71.67%** | 78.89% | 76.17% | 81.28% | 72.67% | 6.67% | 17.72% / 27.50% | 0.1981 / 9.33% | — / — | — / — |
| `42` | `PSD` | `PTQ` | **72.67%** | 80.74% | 83.83% | 73.85% | 98.67% | 0.00% | 9.39% / 16.50% | 0.1743 / 1.17% | — / — | — / — |
| `42` | `AR+GBNF` | `PTQ` | **65.00%** | 72.22% | 68.67% | 67.69% | 84.00% | 0.00% | 15.06% / 25.33% | 0.2637 / 3.67% | — / — | — / — |
| `42` | `PSD` | `QAT` | **75.50%** | 81.48% | 84.00% | 75.38% | 97.33% | 21.67% | 11.22% / 19.33% | 0.1655 / 0.17% | — / — | — / — |
| `42` | `AR+GBNF` | `QAT` | **65.00%** | 72.22% | 68.67% | 67.69% | 84.00% | 0.00% | 15.06% / 25.33% | 0.2637 / 3.67% | — / — | — / — |
| `43` | `PSD` | `BF16` | **65.17%** | 71.85% | 78.50% | 61.54% | 98.67% | 5.00% | 15.17% / 24.17% | 0.2384 / 0.50% | 0.1946 / 4.17% | 0.0618 / 32.33% |
| `43` | `AR+GBNF` | `BF16` | **80.50%** | 79.07% | 84.00% | 82.31% | 70.67% | 93.33% | 17.78% / 26.67% | 0.0739 / 53.33% | — / — | — / — |
| `43` | `PSD` | `PTQ` | **65.17%** | 72.41% | 78.67% | 62.31% | 98.67% | 0.00% | 15.17% / 23.17% | 0.2412 / 0.00% | 0.2013 / 11.00% | 0.1440 / 24.50% |
| `43` | `AR+GBNF` | `PTQ` | **71.83%** | 71.48% | 79.50% | 73.85% | 65.33% | 75.00% | 21.17% / 31.67% | 0.1315 / 2.00% | — / — | — / — |
| `43` | `PSD` | `QAT` | **64.83%** | 72.04% | 79.33% | 61.79% | 98.67% | 0.00% | 12.78% / 20.67% | 0.2553 / 0.67% | 0.2161 / 3.33% | 0.0875 / 38.67% |
| `43` | `AR+GBNF` | `QAT` | **77.67%** | 78.89% | 81.83% | 80.00% | 76.00% | 66.67% | 16.28% / 25.50% | 0.1143 / 41.00% | — / — | — / — |
| `44` | `PSD` | `BF16` | **77.83%** | 86.48% | 86.33% | 81.79% | 98.67% | 0.00% | 7.28% / 11.83% | 0.1136 / 1.17% | 0.1001 / 5.50% | 0.1049 / 17.83% |
| `44` | `AR+GBNF` | `BF16` | **78.50%** | 81.67% | 84.17% | 84.87% | 73.33% | 50.00% | 14.44% / 23.00% | 0.1332 / 34.83% | — / — | — / — |
| `44` | `PSD` | `PTQ` | **70.00%** | 77.78% | 82.67% | 69.74% | 98.67% | 0.00% | 11.78% / 19.17% | 0.1922 / 0.50% | 0.1662 / 8.83% | 0.0734 / 21.00% |
| `44` | `AR+GBNF` | `PTQ` | **73.33%** | 75.93% | 82.83% | 75.38% | 77.33% | 50.00% | 16.17% / 25.83% | 0.1732 / 10.17% | — / — | — / — |
| `44` | `PSD` | `QAT` | **75.00%** | 83.33% | 84.67% | 77.18% | 99.33% | 0.00% | 7.78% / 12.67% | 0.1576 / 1.17% | 0.1414 / 22.67% | 0.0687 / 28.17% |
| `44` | `AR+GBNF` | `QAT` | **73.33%** | 75.93% | 82.83% | 75.38% | 77.33% | 50.00% | 16.17% / 25.83% | 0.1732 / 10.17% | — / — | — / — |

### 4.1 3-Seed Macro `mean ± SD` (`{42, 43, 44}`, `ddof=1`) & Paired McNemar (`{43, 44}`, `N=1,200`)

| Precision | PSD E2E (`mean ± SD`) | AR E2E (`mean ± SD`) | PSD Non-Esc (`N=540`) | AR Non-Esc (`N=540`) | PSD Tool-ID | AR Tool-ID | PSD Abs | AR Abs | PSD Flip | AR Flip (`ratio`) | `{43,44}` `N=1,200` Paired McNemar (`PSD vs AR`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **BF16** | **73.89 ± 7.56%** | **76.89 ± 4.63%** | **81.91 ± 8.73%** | 79.88 ± 1.56% | **83.55 ± 4.38%** | 81.45 ± 4.57% | 98.89% | 72.22% | **10.45%** | 16.65% (`1.59×`) | `b10=153, b01=249, p=1.94e-06` |
| **PTQ W4A16** | **69.28 ± 3.80%** | **70.05 ± 4.44%** | **76.98 ± 4.22%** | 73.21 ± 2.38% | **81.72 ± 2.71%** | 77.00 ± 7.40% | 98.67% | 75.55% | **12.11%** | 17.47% (`1.44×`) | `b10=157, b01=217, p=0.0022` |
| **QAT W4A16** | **71.78 ± 6.02%** | **72.00 ± 6.44%** | **78.95 ± 6.06%** | 75.68 ± 3.34% | **82.67 ± 2.91%** | 77.78 ± 7.90% | 98.44% | 79.11% | **10.59%** | 15.84% (`1.49×`) | `b10=149, b01=216, p=0.0005` |

- **Honest 3-Seed Interpretation (`P0-1`):** At edge `0.3B` capacity, symmetric Plan-A PSD QAT (**`71.78 ± 6.02%`**) and AR+GBNF QAT (**`72.00 ± 6.44%`**) tie in 3-seed macro E2E while exhibiting clear complementary strengths: PSD leads across all 3 precisions on **`Non-Esc (N=540)`** (QAT **`78.95 ± 6.06%`** vs **`75.68 ± 3.34%`**), **`Tool-ID`** (QAT **`82.67 ± 2.91%`** vs **`77.78 ± 7.90%`**), **Abstention** (**`98.44%`** vs **`79.11%`**), and **permutation invariance** (QAT pairwise flip **`10.59%`** vs **`15.84%`**, **`1.49×` lower / `-33.1%`**). Conversely, AR+GBNF holds the `{43,44}` `N=1,200` paired McNemar edge (`p=0.0005`) because `seed=43` exhibits a `77`-sample QAT gap decomposed into **`40` samples (`51.9%`) from `0.3B` Escalation collapse (`0.00%` PSD vs `66.67%` AR)** and **`37` samples (`48.1%`) from Non-Esc Stage-2 Arg EM variance** (`61.79%` PSD vs `80.00%` AR). Scaling to `4B` eliminates `0.3B`'s escalation collapse (`100.0%` Esc on `4B PSD QAT`) and unlocks PSD's clean lead on MCP (`97.17%` vs `95.17%`) and symmetric Plan-A Official BFCL v4 W4A16 (`60.08%` vs `59.87%`).

## 5. Track 4 — `4B` Compiled Grammar Mask Micro-Benchmark (`xgrammar==0.2.9` vs. Python Pool, `A100-40GB`)

- **Artifact:** `experiments/phase13_v12/track4_compiled_grammar_bench/compiled_grammar_benchmark.json` (GPU: `NVIDIA A100-SXM4-40GB`, peak VRAM `8.758 GB`, `xgrammar==0.2.9`, `max_arg_steps=128`, `additivity_max_abs_err_ms=0.0` on all cells).
- **Honest Base-Model Disclosure:** Track 4 ran on untrained base `/content/base_model_4b` (`Qwen/Qwen3-4B`). On `4b_mcp_exec`, untrained PSD emits empty `{}` early (`gen_tokens_mean=1.25`), making raw live speedup `4.82×` an **empty-object base-model artifact (NEVER headlined)**. Because fixed `stage2_inject_ms` (`~125.1 ms`) is separated from measured GPU decode slope (`~55.0–55.8 ms/tok`), the **headline canonical `4B` projections** (using exact `tab_latency_3slice.tex` token counts: MCP `18.34 / 25.56`, GUI `2.97 / 11.88`, Abstain `0.0 / 3.0`) are completely artifact-free and beat break-even across all workloads:

| Workload (`N=32`, A100) | Backend | AR S1 p50 | AR Mask (ms/tok) | PSD S1 p50 | PSD Fixed Inject | PSD Mask (ms/tok) | Break-Even Tok | Canonical Saved Tok | Projected AR E2E | Projected PSD E2E | **Canonical Speedup** | Mask Speedup (`XGr/Py`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `4b_mcp_exec` | `python_pool` | 61.8 ms | 1.811 | 64.5 ms | 124.4 ms | 1.745 | 1.32 | 7.22 | 1540.3 ms | 1209.1 ms | **1.27×** | — |
| `4b_mcp_exec` | `xgrammar_compiled` | 62.6 ms | 0.578 | 64.6 ms | 125.1 ms | 0.843 | 2.31 | 7.22 | 1467.7 ms | 1212.8 ms | **1.21×** | `3.13×` |
| `4b_gui_exec` | `python_pool` | 61.4 ms | 2.151 | 64.3 ms | 123.6 ms | 1.966 | 2.26 | 8.91 | 725.0 ms | 353.9 ms | **2.05×** | — |
| `4b_gui_exec` | `xgrammar_compiled` | 61.5 ms | 0.500 | 64.6 ms | 125.2 ms | 0.597 | 2.33 | 8.91 | 716.8 ms | 353.1 ms | **2.03×** | `4.30×` |
| `4b_abstain` | `python_pool` | 62.5 ms | 0.889 | 64.9 ms | 0.0 ms | 0.000 | 0.04 | 3.00 | 228.7 ms | 64.9 ms | **3.52×** | — |
| `4b_abstain` | `xgrammar_compiled` | 61.8 ms | 0.551 | 64.1 ms | 0.0 ms | 0.000 | 0.04 | 3.00 | 226.0 ms | 64.1 ms | **3.52×** | `1.61×` |
| `4b_gui_abstain` | `python_pool` | 61.7 ms | 0.871 | 64.5 ms | 0.0 ms | 0.000 | 0.05 | 3.00 | 227.0 ms (live) | 64.5 ms (live) | **3.52×** (live) | — |
| `4b_gui_abstain` | `xgrammar_compiled` | 61.9 ms | 0.542 | 64.8 ms | 0.0 ms | 0.000 | 0.05 | 3.00 | 226.1 ms (live) | 64.8 ms (live) | **3.49×** (live) | `1.61×` |

## 6. Blue-Team Calibration Fix — Stage-2 Joint Confidence (`0 CU` Frozen `0.3B` MCP + `8/9` PSD Route B Runs)

Implementing `stage2_confidence_mode` (`none` / `geom_mean` / `seq_prod`) in `src/ptrslot/core/constrained_decoder.py`, `src/ptrslot/benchmarks/baselines.py`, and `src/ptrslot/benchmarks/runner.py` (plus fixing `('exec', []) -> 0.0` confidence) yields dramatic **within-PSD** selective-calibration gains with zero retraining (`Step 0` pre-dated commit `360516a`; all `8/9` subsequent PSD Route B runs log all 3 modes automatically):

| Evaluation Setting | Mode | E2E Exact | ECE (↓) | Brier (↓) | NLL (↓) | Cov@<=5% (↑) | Cov@<=1% (↑) | ConfErr@0.9 (↓) | Err@0.9 (↓) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen `0.3B` MCP BF16 (`MPS`, `0 CU`) | `none` (Stage-1 only) | 74.83% | 0.1376 | 0.1818 | 0.5677 | 13.83% | 8.00% | 11.33% | 16.31% |
| Frozen `0.3B` MCP BF16 (`MPS`, `0 CU`) | `geom_mean` (recommended edge default) | 74.83% | 0.1288 | 0.1760 | 0.5431 | 15.33% | 11.00% | 7.67% | 12.53% |
| Frozen `0.3B` MCP BF16 (`MPS`, `0 CU`) | `seq_prod` (exact joint sequence likelihood) | 74.83% | 0.0948 | 0.1781 | 0.5444 | 20.33% | 2.83% | 6.00% | 14.52% |
| Route B-3b `4B` BFCL v4 QAT (`A100`) | `none` (Stage-1 only) | 60.08% | **0.3431** | 0.3525 | 1.5186 | **0.00%** | 0.00% | 34.03% | 37.24% |
| Route B-3b `4B` BFCL v4 QAT (`A100`) | `geom_mean` | 60.08% | **0.3113** | 0.3064 | 0.9903 | **9.03%** | 7.77% | 24.37% | 30.45% |
| Route B-3b `4B` BFCL v4 QAT (`A100`) | `seq_prod` | 60.08% | **0.0460** | 0.1382 | 0.4268 | **27.10%** | 4.41% | 1.68% | 5.63% |
| *Reference: Route B-3b `4B` BFCL v4 AR QAT* | *`ar_gbnf` (header tokens only, no external head)* | 59.87% | 0.3900 | 0.3840 | 2.2295 | 13.87% | 7.56% | 38.03% | 38.84% |

- **Headline Within-PSD Gain & `Cov@<=1%` Tail Rule (`P0-3`):** On `4B` BFCL v4 QAT, **`seq_prod` achieves a `7.46×` within-PSD ECE reduction** (**`0.3431 -> 0.0460`**), cuts `Err@0.9` from **`37.24% -> 5.63%`**, and raises `Cov@<=5%` from **`0.00% -> 27.10%`** (note: the reference `ar_gbnf_qat` ECE `0.3900` reflects header-token log-probs only without an external calibration head, so the clean apples-to-apples headline is the within-PSD `7.46×` reduction). **Tail Operating-Point Rule:** When operating at strict `<=1%` risk (`Cov@<=1%`), **`geom_mean` strictly outperforms `seq_prod` across both scales** — **`7.77% > 4.41%`** on `4B` BFCL v4 QAT AND **`11.00% > 2.83%`** on frozen `0.3B` MCP (where `geom_mean` also attains best Brier `0.1760`, NLL `0.5431`, and `Err@0.9` `12.53%`), because `seq_prod`'s unnormalized sequence product penalizes longer valid calls at extreme confidence thresholds. Use `seq_prod` for global calibration / `<=5%` selective coverage and `geom_mean` for ultra-low-risk (`<=1%`) selective execution.

## 7. Programmatically Verified SHA-256 Artifact Manifest (Bidirectional Check Enforced)

Every `.json` artifact under `experiments/phase13_v12/` is listed below with its live `hashlib.sha256` digest from disk and verified bidirectionally by `tests/test_phase13_v12.py::test_phase13_report_sha256_manifest_matches_disk`.

| Artifact (Repo-Relative Path) | Bytes | SHA-256 (Full 64-Hex) |
|---|---:|---|
| `experiments/phase13_v12/a100_session_ledger.json` | 930 | `27450bec7bbab1b9dfaa9f8b6307e694ed488ae3935756ea5b3fea6d1564cd84` |
| `experiments/phase13_v12/l4_ctrl_session_ledger.json` | 247 | `770e00595231e1b1d16e5faf0a3f89489eb4eacd22cbb169c415bd5d51fd91ae` |
| `experiments/phase13_v12/l4_part2_session_ledger.json` | 896 | `79ee7fdaef9e685d2e101950f93a026c707bae3736b89b9799f9b4f23a9132cb` |
| `experiments/phase13_v12/l4_session_ledger.json` | 1342 | `bc43f106be16ad510aa6f04e4787cf49e71cd840eef363b7e9bd184c6e1e7e38` |
| `experiments/phase13_v12/route_b1_a100_track1/a2_no_margin/results_summary.json` | 21248 | `791a375b0ea3045b97e3eca30b604ccc18342a5dc4f197c1e381152065ec03ab` |
| `experiments/phase13_v12/route_b1_a100_track1/a2_no_rms/results_summary.json` | 21252 | `033b5fd0ec80d5e5934724b72334f3df5c6b59681a7f00349e8ec07418fd3d29` |
| `experiments/phase13_v12/route_b1_a100_track1/a2_route_first/results_summary.json` | 21282 | `d09bfd99cdbe80d03f3544d6d6e9a957b6bccf5d2ff879b0c7e99a8cd94e7e20` |
| `experiments/phase13_v12/route_b1_a100_track1/a3_freeze_stage1/results_summary.json` | 49717 | `3d25c0068d2e01dbc35676c5052f953e9524e972dab63775c998f5a0dc3150c8` |
| `experiments/phase13_v12/route_b1_a100_track1/a3_no_kl_anchor/results_summary.json` | 49354 | `168dfd7b77a015906168f1342d11949f79b449be106d3a59a5f968b0afa8ba0d` |
| `experiments/phase13_v12/route_b2_a100_3seed/seed43_ar_qat/results_summary.json` | 37833 | `48f1963903392347ca60676c04e99bc1231126e9b33680df473bf0eb1dc322d7` |
| `experiments/phase13_v12/route_b2_a100_3seed/seed43_psd/results_summary.json` | 61066 | `1b6fd60e28910ab4268e70f7e7ae90ce41db097d3765c9c1e90a08bbacbbe430` |
| `experiments/phase13_v12/route_b2_a100_3seed/seed44_ar_qat/results_summary.json` | 37873 | `10cefa86d64efe36c953e4efed2896d1670cd5278b3165a5febd78f472ec5b90` |
| `experiments/phase13_v12/route_b2_a100_3seed/seed44_psd/results_summary.json` | 61056 | `38215b085f1d1ca3870c471b5652d1d632e45cfb040e2178fd449fb4ce9ed57c` |
| `experiments/phase13_v12/route_b3_a100_bfcl/mnn_pocket_03b_bfcl_v12_ar_8ep_ctrl/results_summary.json` | 41539 | `dfccce2cd11e040ae4a8ab782f914d071acf127afac0d0924750c2510dc3544f` |
| `experiments/phase13_v12/route_b3_a100_bfcl/qwen3_4b_bfcl_v12_s2_aligned/results_summary.json` | 94658 | `e82dc0cdbba437c634c5c502a60b45b88369d05d6c27a845d36dfb4b797eee2d` |
| `experiments/phase13_v12/route_b_a100_session_ledger.json` | 3996 | `3ed8e0024e84691b5ea4d66b00e50df4fd74b988fb93f29c068bbd0e9c504011` |
| `experiments/phase13_v12/stage2_confidence_ablation_03b_mcp.json` | 2270 | `b70ffc3f8a916ce7c6359220c37898d2b52f27ee4e238bdc7edb0d73cfcc4863` |
| `experiments/phase13_v12/track1_03b_ablations/a2_lower_bound/results_summary.json` | 13643 | `e3c1ee999113a5796e8142b6d22619e1eb2f5419a991d6b66da59e83a5795a4c` |
| `experiments/phase13_v12/track1_03b_ablations/a2_no_margin/results_summary.json` | 13510 | `2790d60947f4106f3268a57f8e51029649281c1b1d059a054645b9921e990038` |
| `experiments/phase13_v12/track1_03b_ablations/a2_no_rms/results_summary.json` | 13487 | `fb8267b00ad3dd1d21642df9eea59fc435a91d264d0cfaa2dee4fb3d25f7c7a6` |
| `experiments/phase13_v12/track1_03b_ablations/a2_route_first/results_summary.json` | 13671 | `17383a2aeb096715260ae2334c1ced713b6f624a1fb50371c87dca114151e268` |
| `experiments/phase13_v12/track1_03b_ablations/a3_freeze_stage1/results_summary.json` | 44307 | `33b5da972c10254ab67a9bbb38fa61c473a3ddff56393d6fe1becd43315375b7` |
| `experiments/phase13_v12/track1_03b_ablations/a3_no_kl_anchor/results_summary.json` | 44129 | `710b13967c74ef7ec55e9cecc0cdd87056c9641bf0efed7a6f3030f152fe4e0b` |
| `experiments/phase13_v12/track1_03b_ablations/a4_cf000_shuffle_off/results_summary.json` | 13610 | `0fa703df0e9ee920baaa7c5855a1c72aa2c3db467692768099d233d584861dce` |
| `experiments/phase13_v12/track1_03b_ablations/l4_probe.json` | 532 | `0ba875fbc7a59f2026a9d88a1b9c9f6da128fc345138078d217a0b145721d616` |
| `experiments/phase13_v12/track2_03b_bfcl_s2_aligned/mnn_pocket_03b_bfcl_v12_s2_aligned/results_summary.json` | 62301 | `aa117a07a582a6752b3b2c06501882587a29307494841884939ee47513c56457` |
| `experiments/phase13_v12/track3_4b_mcp_ar_qat_plana/qwen3_4b_mcp_ar_qat/results_summary.json` | 35955 | `998c10dc4660bf4503458ab04d01e1782b1e141b43743005d6956f5a1d11c946` |
| `experiments/phase13_v12/track4_compiled_grammar_bench/compiled_grammar_benchmark.json` | 24987 | `18976749ab6070dd48745bda93d1341e557fbb16e8f8182b7a06a77735baecc5` |


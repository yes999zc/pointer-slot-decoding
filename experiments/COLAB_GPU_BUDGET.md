# Colab GPU Compute & CU Budget Approval Sheet (Phase 2B Proposal)

> **Status: PENDING OWNER APPROVAL — ZERO GPU / ZERO COLAB SESSIONS LAUNCHED IN PHASE 2A.**
> No cloud GPU session will be started until the owner explicitly approves one or more staged batches below.

---

## 1. Plain-Language Executive Summary

We have finished building and locally CPU-testing all Phase 2A code, configs, and evaluation suites for **Benchmark #2 (BFCL + Near-Neighbor MCP Tool Catalogs)** and **Benchmark #3 (GUI / UI Element Control, extending `GUI-JEV`)**.

To populate the paper's multi-scale results (`0.3B`, `4B`, `8B`) and 4-axis ablation tables (`A1–A4`), we propose executing cloud training & evaluation in **three small, independently approvable batches** instead of one large monolithic run:

- **Batch 1 (Low-Cost Validation — ~15–25 CU, ~0.6%–0.9% of balance):** Proves the full pipeline on `MNN-Pocket-0.3B` across both new benchmarks + all 4 ablation axes (`A1–A4`). Safe gate before touching 4B/8B.
- **Batch 2 (Mid-Scale 4B — ~35–55 CU, ~1.3%–2.1% of balance):** Runs `Qwen3-4B` across all 3 paradigms (`AR+GBNF`, `Pointer-Only`, `PSD BF16/PTQ/QAT`) on both benchmarks.
- **Batch 3 (Large-Scale 8B — ~60–90 CU, ~2.2%–3.4% of balance):** Completes the scaling curve on `Qwen3-8B` across both benchmarks.

**Combined Total Across All 3 Batches:** **~110–170 CU**.

---

## 2. Empirical Cost Anchors (Read-Only Reference from edge companion runtime baselines)

All estimates below are grounded in measured Colab runs from edge companion runtime baselines (read-only reference; never modified):

| Observed Reference Anchor | Hardware | Workload | Measured Wall Time | Measured Rate / Cost |
|---|---|---|---:|---:|
| Round 3 Edge Baseline | Colab L4 (24 GB VRAM) | `MNN-Pocket-0.3B`, 5 epochs (3A+3B+3C) | `~2.0 hr` | `2.73 CU/hr` (`5.50 CU` total) |
| Commercial `v3.8` Full Run | Colab G4 (96 GB RTX PRO 6000) | `MNN-Pocket-0.3B`, 48k rows, 5 epochs | `2.44 hr` | Reference G4 throughput (~`13–15 CU/hr` planning band) |

**Scaling assumptions for Phase 2B configs (`configs/scales/` & `configs/ablations/`):**
- Phase 2B configs use `2,400` train / `480` valid / `600` test samples (20× smaller row count than `v3.8`'s 48k rows, with `32–36` catalog candidates per sample).
- `0.3B` runs comfortably on **L4 (24 GB)** at `2.73 CU/hr` (or fast-batched on G4 if desired).
- `4B` and `8B` runs (especially Stage 3C W4A16 Self-OPD QAT, which keeps a frozen BF16 teacher alongside the FP32-master QAT student) require **G4 (96 GB RTX PRO 6000)** to avoid OOM and keep batch throughput high.

---

## 3. Staged, Independently Approvable Batches

### Batch 1 — Low-Cost Validation (`MNN-Pocket-0.3B` + Full Ablations A1–A4)
**Estimated Budget:** **`15–25 CU`** | **Recommended Hardware:** Colab L4 (`2.73 CU/hr`) | **Estimated Wall Time:** `5.5–9.0 hr` total (split cleanly across short checkpoints)

| Config File | Scope | Paradigms / Variants | Est. Wall Time (L4) | Est. CU |
|---|---|---|---:|---:|
| `configs/scales/mnn_pocket_03b_mcp.yaml` | Benchmark #2 (MCP, K=32) | `ar_gbnf`, `pointer_only`, `psd` (BF16/PTQ/QAT) | `~1.0–1.5 hr` | `3–4 CU` |
| `configs/scales/mnn_pocket_03b_gui.yaml` | Benchmark #3 (GUI, K=36) | `ar_gbnf`, `pointer_only`, `psd` (BF16/PTQ/QAT) | `~1.0–1.5 hr` | `3–4 CU` |
| `configs/ablations/a1_paradigm.yaml` | Axis A1 (reuses main 0.3B runs + clean deltas) | 6 variants (mostly shared with above) | `~0.5 hr` | `1–2 CU` |
| `configs/ablations/a2_causal_margin.yaml` | Axis A2 (`entity_first` vs `route_first`, `margin`, `rms_norm`) | 5 variants (1 shared + 4 incremental, 1-ep 3C skipped for BF16-only) | `~1.2–2.0 hr` | `3–5 CU` |
| `configs/ablations/a3_kl_qat.yaml` | Axis A3 (`lambda_kl=0.5/0.0`, `freeze_stage1_in_3c`, BF16/PTQ/QAT) | 5 variants (3 unique training runs) | `~1.2–2.0 hr` | `3–6 CU` |
| `configs/ablations/a4_cf_permutation.yaml` | Axis A4 (`cf=0.25/0.0`, `shuffle=true/false`) | 4 variants (3 incremental BF16 runs) | `~0.8–1.5 hr` | `2–4 CU` |
| **Batch 1 Subtotal** | **0.3B Main + Full A1–A4** | **All 6 configs** | **`~5.7–9.0 hr`** | **`15–25 CU`** |

**Go/No-Go Gate after Batch 1:** Inspect `results_summary.json` for `0.3B` (verify leakage audit `passed=true`, PSD > AR+GBNF on near-neighbor errors, Pointer-Only `arg_em="N/A"` vs PSD high `free_arg_em_pct`, and QAT recovery over PTQ) before authorizing Batch 2.

---

### Batch 2 — Mid-Scale 4B (`Qwen3-4B` on Benchmark #2 & Benchmark #3)
**Estimated Budget:** **`35–55 CU`** | **Recommended Hardware:** Colab G4 (96 GB RTX PRO 6000) | **Estimated Wall Time:** `2.5–4.0 hr`

| Config File | Scope | Paradigms / Variants | Est. Wall Time (G4) | Est. CU |
|---|---|---|---:|---:|
| `configs/scales/qwen3_4b_mcp.yaml` | Benchmark #2 (MCP, K=32) | `ar_gbnf`, `pointer_only`, `psd` (BF16 / W4A16 PTQ / W4A16 QAT) | `~1.2–2.0 hr` | `18–28 CU` |
| `configs/scales/qwen3_4b_gui.yaml` | Benchmark #3 (GUI, K=36) | `ar_gbnf`, `pointer_only`, `psd` (BF16 / W4A16 PTQ / W4A16 QAT) | `~1.2–2.0 hr` | `17–27 CU` |
| **Batch 2 Subtotal** | **4B Scaling Point** | **2 configs** | **`~2.4–4.0 hr`** | **`35–55 CU`** |

**Go/No-Go Gate after Batch 2:** Verify 4B scaling gains and quantization gap on both benchmarks before authorizing Batch 3.

---

### Batch 3 — Large-Scale 8B (`Qwen3-8B` Scaling Curve Completion)
**Estimated Budget:** **`60–90 CU`** | **Recommended Hardware:** Colab G4 (96 GB RTX PRO 6000) | **Estimated Wall Time:** `4.2–6.5 hr`

| Config File | Scope | Paradigms / Variants | Est. Wall Time (G4) | Est. CU |
|---|---|---|---:|---:|
| `configs/scales/qwen3_8b_mcp.yaml` | Benchmark #2 (MCP, K=32) | `ar_gbnf`, `pointer_only`, `psd` (BF16 / W4A16 PTQ / W4A16 QAT) | `~2.1–3.2 hr` | `30–45 CU` |
| `configs/scales/qwen3_8b_gui.yaml` | Benchmark #3 (GUI, K=36) | `ar_gbnf`, `pointer_only`, `psd` (BF16 / W4A16 PTQ / W4A16 QAT) | `~2.1–3.3 hr` | `30–45 CU` |
| **Batch 3 Subtotal** | **8B Scaling Curve** | **2 configs** | **`~4.2–6.5 hr`** | **`60–90 CU`** |

---

## 4. Budget Summary Table

| Batch | Target Model(s) | Hardware | Est. CU Range | Approval Status |
|---|---|---|---:|---:|---|
| **Batch 1** | `MNN-Pocket-0.3B` (Main + A1–A4) | L4 (24 GB) | `15–25 CU` | `0.6%–0.9%` | `[ ] Pending` |
| **Batch 2** | `Qwen3-4B` (MCP + GUI) | G4 (96 GB) | `35–55 CU` | `1.3%–2.1%` | `[ ] Pending` |
| **Batch 3** | `Qwen3-8B` (MCP + GUI) | G4 (96 GB) | `60–90 CU` | `2.2%–3.4%` | `[ ] Pending` |
| **Total (All 3)** | **`0.3B + 4B + 8B` + `A1–A4`** | **L4 / G4** | **`110–170 CU`** | **`4.1%–6.4%`** | **`[ ] Pending`** |

---

## 5. Mandatory Operational Guardrails (Non-Negotiable)

Every cloud GPU run executed after approval MUST obey all five guardrails:

1. **Confirm Shared GPU Idle Window First:**
   - Before allocating any Colab runtime, verify there are **0 conflicting active Colab training jobs** so we never contend for GPU quotas or interrupt production runs.
2. **Strict Single-Session Cap:**
   - Never hold more than **1 active Colab GPU runtime** simultaneously. Complete, pull artifacts, and terminate the current runtime before starting the next batch.
3. **Mid-Run Artifact & Metric Persistence (Drive + Local Pull):**
   - Persist compact `results_summary.json` and per-stage JSON logs to Google Drive / local workspace immediately after each config finishes (not just at the end of a multi-hour notebook).
   - Never commit large checkpoints (`.safetensors`, `.pt`, `.bin`, `.gguf`), raw `.jsonl` dumps, or generated datasets to Git — only small aggregate `results_summary.json` files pass `scripts/check_repo_hygiene.py`.
4. **Hard Cost-Stop Circuit Breaker:**
   - If any single batch exceeds **1.25×** its upper CU estimate (e.g., >31 CU for Batch 1, >69 CU for Batch 2, >112 CU for Batch 3), abort immediately, pull completed results, and report back to the owner.
5. **Mandatory Teardown Verification:**
   - After every run (whether succeeded, stopped, or errored), explicitly disconnect/delete the Colab runtime and verify both:
     - `Active assignments: 0`
     - Burn rate confirmed `0.00 CU/hr`
   - Log actual CU consumed in the batch report before moving to the next batch.

---

## 6. Owner Sign-Off Options

Reply with any of:
- **"Approve Batch 1 only (15–25 CU)"** *(recommended first step)*
- **"Approve Batches 1 + 2 (50–80 CU)"**
- **"Approve All Batches 1–3 (110–170 CU)"**
- **"Hold / Adjust"** with any requested change to dataset sizes, epoch counts, or hardware tier.

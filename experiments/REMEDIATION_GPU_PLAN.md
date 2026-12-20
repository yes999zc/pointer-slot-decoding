# Phase 4B Remediation GPU Plan & Zero-GPU Paper Rewrite Checklist

> **Status: PRE-FLIGHT READY (ROUND-3 RED-TEAM HARDENED) — ZERO GPU SPENT IN PHASE 4A.**
> Every P0, P1, and P2 finding from Round 1, Round 2, AND Round 3 Red-Team Audit is resolved, unit-tested, and gated behind `.venv/bin/python scripts/preflight_experiment_audit.py` (All 5 Gates):
> - **Round-3 P0-1:** `ar_gbnf_qat_w4a16` now uses `AdamW(..., foreach=False)` (plus `fused=True` on CUDA) in `standard` mode, defaults `>=4B` CUDA models (`>=3.5B` params) to memory-safe `bf16_sr_full` + gradient checkpointing (`~34 GB` VRAM on 4B instead of `~96–104 GB` OOM), and has automatic `OutOfMemoryError` fallback to `bf16_sr_full`.
> - **Round-3 P0-2:** `bfcl_ast_eval.py` dynamically resolves a valid key in upstream `bfcl_eval.constants.model_config.MODEL_CONFIG_MAPPING` (default `"qwen3-4b"`, `underscore_to_dot=False`, `deepcopy` inputs; never hardcoding nonexistent `"Qwen/Qwen3-4B"`), and `runner.py` protects optional parity logging from aborting JSON persistence.
> - **Round-3 P0-3:** `quantization.py` row-chunks `fake_quant_affine` and `W4A16STELinear` / `W4A16STEEmbedding.as_linear` for large vocabulary heads (`[151936, 4096]`), cutting 8B untied `lm_head` peak transient VRAM from `~9.8–11 GB` to `<0.5 GB` with bit-exact forward parity and identical STE gradients.
> - **Round-3 P0-4:** Written strictly for a **FRESH, EMPTY 24h Colab G4 VM** (ZERO pre-existing `/content/` checkpoints assumed; ZERO broken checkpoint-reuse math; every single command below is copy-paste-runnable and CLI-verified).
> - **Round-3 P1-1..P1-6 & P2:** MCP `BalancedJsonGrammar` fused-BPE closing guard, `array<int>` nested type enforcement, Official BFCL `max_stage2_steps=256`, 100% removal of `train`/`valid`/`test` split tokens from MCP argument values + preflight hard scan, strict `--resume` clean-audit guard, unified `ar_qat.py` training/optimizer path + per-paradigm `quantization_backend` in `latency_rebench.json`, and zero in-place dtype mutation in teacher hidden caching.
>
> **Hard Rule:** Do NOT allocate any cloud GPU session until `python3 scripts/preflight_experiment_audit.py` exits `0` AND the owner approves either **Tier 1** or **Tier 2** below.

---

## 1. Fresh Empty 24h G4 VM Assumptions & Environment Setup

This plan assumes a **brand-new, completely empty Colab G4 VM** (`RTX PRO 6000 Blackwell`, `96 GB VRAM`, `12.35 CU/hr`, 24h max session) and optional **Colab L4** (`24 GB VRAM`, `2.73 CU/hr`).
**Zero prior `/content/psd_checkpoints` or fused model directories exist on disk.** Every training task runs cleanly from HuggingFace base weights and writes its own synchronized 3-slice latency directly via `evaluate_predictor_suite()` using the real trained weights—so no separate untrained `latency_rebench` pass is needed. (Optional `--save-fused-ckpt` is supported on all runners if you wish to persist `fused_model/` and `ar_fused_model/` within the same VM session for ad-hoc re-profiling.)

### 1.1 Main Training Environment Bootstrap (Fresh Colab G4 / L4)

```bash
# Pin compatible transformers to avoid 5.x past_key_values / gradient_checkpointing deprecation churn (P2-2)
pip install -q "transformers>=4.51.0,<5.0.0" peft safetensors pyyaml accelerate
pip install -q --no-deps -e .
python3 scripts/preflight_experiment_audit.py
```

### 1.2 Verified Official Berkeley `bfcl-eval==2026.3.23` Setup (Isolated Venv — NEVER `--no-deps`!)

> **Empirically Verified Packaging Constraint (`bfcl-eval==2026.3.23`):**
> 1. `pip install --no-deps bfcl-eval==2026.3.23` **ALWAYS CRASHES** (`ModuleNotFoundError: No module named 'anthropic'`) because `bfcl_eval/eval_checker/ast_eval/ast_checker.py` imports `MODEL_CONFIG_MAPPING`, which eagerly imports 20+ API SDKs (`anthropic`, `openai`, `mistralai`, `qwen_agent`, etc.).
> 2. Even full installation of `bfcl-eval==2026.3.23` misses the undeclared transitive dependency `soundfile` (imported by `qwen-agent==0.0.34`) AND pins `numpy==1.26.4` + `faiss-cpu==1.11.0`, which conflicts with Colab's main `torch`/`transformers` environment.
> 3. **Verified Clean Solution (Isolated Python 3.11/3.12 Verification Venv):** Keep the main Colab CUDA training environment untouched, and install `bfcl-eval==2026.3.23 soundfile peft` in an isolated `/tmp/bfcl_official_venv` for 100% official AST parity verification (locally verified: **100.00% agreement, 0/1,893 disagreements** across all 1,893 real BFCL v4 samples):

```bash
uv venv --python 3.11 /tmp/bfcl_official_venv
uv pip install --python /tmp/bfcl_official_venv/bin/python bfcl-eval==2026.3.23 soundfile peft

# Smoke-verify official bfcl_eval + dotted function name + nested array<int> + parity
PYTHONPATH=src /tmp/bfcl_official_venv/bin/python -c "
from ptrslot.benchmarks.bfcl_ast_eval import has_official_bfcl_eval, bfcl_ast_check_calls
assert has_official_bfcl_eval(), 'official bfcl_eval import failed'
fn = [{'name': 'weather.get', 'description': 'd', 'parameters': {'type': 'dict', 'properties': {'city': {'type': 'string'}}, 'required': ['city']}}]
r = bfcl_ast_check_calls(fn, [{'item_id': 'weather.get', 'arguments': {'city': 'NYC'}}], [{'weather.get': {'city': ['NYC']}}], use_official_pkg='always')
assert r['valid'] and r['backend'] == 'official_bfcl_eval', r
print('OFFICIAL BFCL CHECKER VERIFIED:', r)
"
```

---

## 2. Realistic Hardware Rate Anchors

All wall-clock and CU projections include the actual Phase 4A additions: **synchronized 3-slice latency** (`exec_matched_catalog`, `abstain_early_exit`, `overall_natural`, up to `3 × 32` cold+warm samples per paradigm), **fair full-parameter `ar_gbnf_qat_w4a16`**, **8B untied `622M` `lm_head` chunked QAT**, and **BFCL `max_stage2_steps=256`**:

| Hardware Tier | Rate | Measured Baseline Anchors + Phase 4A Overhead | Role |
|---|---:|---|---|
| **Colab G4** (`RTX PRO 6000 Blackwell`, 96 GB) | `12.35 CU/hr` | BFCL clean (`0.3B: ~50m`, `4B: ~95m`, `8B: ~155m`); 4B MCP/GUI PSD (`~60m` ea) & AR+QAT (`~55m` ea); 8B MCP/GUI PSD (`~125m` ea) & AR+QAT (`~85m` ea) | All 4B & 8B runs (and all-in-one single-VM 24h runs) |
| **Colab A100-40GB** (`A100 SXM4`, 40 GB) | `~9.5 CU/hr` | BFCL clean (`0.3B: ~55m`, `4B: ~125m`); 0.3B Batch 1 (`~2.2 hr`); 4B MCP/GUI PSD (`~75m` ea) & AR+QAT (`~70m` ea) via `bf16_sr_full` + `gc_3c_only` (`~34–36 GB` peak VRAM) | Adaptive zero-OOM fallback for complete `0.3B + 4B` spotless runs when G4/H100 is unavailable |
| **Colab L4** (`24 GB`) | `2.73 CU/hr` | Batch 1 `0.3B` full suite (`~5.0–5.5 hr`), 0.3B BFCL (`~1.3 hr`), 0.3B AR+QAT (`~0.6 hr`) | Optional low-cost offload for `0.3B` campaigns |

---

## 3. Tier 1 — Core arXiv Must-Run (Fresh Empty 24h G4 VM)

**Goal:** Eliminate every single reject-level flaw (`C1` BFCL prompt leakage, `C2` broken p50 latency, `C3` provenance, `C4` fair `ar_gbnf_qat_w4a16`, Round-2 `P1-1/P1-2/P1-3` clean ablations, and clean 4B MCP/GUI main results) in a single clean 24h G4 session (`~10.3–11.5 hr`, leaving `>12 hr` safety margin).

### T1-A — Clean Leak-Free Official BFCL v4 (`0.3B + 4B + 8B`) + Fair `ar_gbnf_qat_w4a16` + 3-Slice Latency
- **Exact Command (G4, `--resume` checks both `ar_gbnf_qat_w4a16` and `rendered_prompt_audit_passed == True`):**
  ```bash
  python3 scripts/remote_run_remediation.py \
    --mode bfcl_clean \
    --scales 0.3b,4b,8b \
    --out-dir /content/psd_phase4b_remediation \
    --device cuda \
    --gc-3c-only \
    --resume
  ```
- **Realistic Wall-Clock & CU Estimate:**
  - `0.3B` (BFCL + fair `standard` AR QAT + 3-slice latency): `~0.80–0.90 hr` (`9.9–11.1 CU` on G4; or `~1.3 hr` = `3.6 CU` on L4)
  - `4B` (BFCL + fair `bf16_sr_full` AR QAT + 3-slice latency): `~1.50–1.65 hr` (`18.5–20.4 CU` on G4)
  - `8B` (BFCL + fair `bf16_sr_full` AR QAT + chunked 8B `lm_head` QAT + 3-slice latency): `~2.50–2.75 hr` (`30.9–34.0 CU` on G4)
  - **T1-A Subtotal:** **`~4.8–5.3 hr` (`59.3–65.5 CU` all-G4)** *(or `~53.0–58.0 CU` offloading `0.3B` to L4)*.

### T1-B — Clean Same-GPU 0.3B Main (MCP + GUI) & Ablations A2 / A3 / A4
- **Resolves:** Decoupled batch shuffle (`P1-1`), `max_stage2_steps=64` parity (`P1-2`), `margin_mode=top1_top2` (`P1-3`), zero MCP split-name query leakage (`P1-4`), and same-GPU synchronized 3-slice latency (`C2` + `M1`).
- **Exact Command (runs all 13 Batch 1 tasks with exact within-session 3A/fused checkpoint reuse for A3):**
  ```bash
  python3 scripts/remote_run_batch1.py \
    --mode all \
    --out-dir /content/psd_phase4b_remediation/batch1_clean \
    --ckpt-dir /content/psd_phase4b_remediation/ckpts_batch1 \
    --device cuda \
    --resume
  ```
- **Realistic Wall-Clock & CU Estimate:**
  - **On G4 (same VM, fastest):** **`~1.8–2.1 hr` (`22.2–25.9 CU`)**
  - **On L4 (lowest cost):** **`~5.0–5.5 hr` (`13.7–15.0 CU`)**

### T1-C — Fair 4B MCP & GUI (Clean PSD + Fair Full-Param `ar_gbnf_qat_w4a16` + Real 3-Slice Latency)
- **Resolves:** Clean 4B MCP (`environment=mcp_gateway`, zero `train`/`valid`/`test` split tokens in queries), 4B GUI `max_stage2_steps=64`, real trained-weight 3-slice latency on identical G4 hardware, and apples-to-apples full-parameter `ar_gbnf_qat_w4a16` (using OOM-safe `bf16_sr_full` + `gc_3c_only`).
- **Exact Commands (G4):**
  ```bash
  # 1. Clean 4B MCP & GUI PSD (BF16 / PTQ / QAT + Pointer-Only + real 3-slice latency)
  python3 scripts/remote_run_batch2.py \
    --mode task --task qwen3_4b_mcp_psd \
    --out-dir /content/psd_phase4b_remediation/batch2_clean \
    --ckpt-dir /content/psd_phase4b_remediation/ckpts_batch2 \
    --device cuda --gc-3c-only --resume

  python3 scripts/remote_run_batch2.py \
    --mode task --task qwen3_4b_gui_psd \
    --out-dir /content/psd_phase4b_remediation/batch2_clean \
    --ckpt-dir /content/psd_phase4b_remediation/ckpts_batch2 \
    --device cuda --gc-3c-only --resume

  # 2. Fair 4B MCP & GUI AR+GBNF (BF16 / PTQ / full-param W4A16 Self-OPD QAT + real 3-slice latency)
  python3 scripts/remote_run_remediation.py \
    --mode fair_ar_qat_mcp_gui \
    --tasks qwen3_4b_mcp_ar_qat,qwen3_4b_gui_ar_qat \
    --out-dir /content/psd_phase4b_remediation \
    --device cuda --gc-3c-only --resume
  ```
- **Realistic Wall-Clock & CU Estimate (G4):**
  - `qwen3_4b_mcp_psd` + `qwen3_4b_gui_psd`: `~1.9–2.1 hr` (`23.5–25.9 CU`)
  - `qwen3_4b_mcp_ar_qat` + `qwen3_4b_gui_ar_qat`: `~1.8–2.0 hr` (`22.2–24.7 CU`)
  - **T1-C Subtotal:** **`~3.7–4.1 hr` (`45.7–50.6 CU`)**.

---

## 4. Tier 2 — Full Top-Venue Spotless (Tier 1 + Clean 8B MCP/GUI + 0.3B Fair AR QAT)

**Goal:** Close every single scale cell (`0.3B`, `4B`, `8B` × `BFCL`, `MCP`, `GUI`) with zero legacy contamination, fixed 8B untied `622M` `lm_head` chunked QAT, converged 8B LR (`--lr-8b-safeguard`: `1.5e-4 / 8e-5 / 1.5e-5`), and fair `ar_gbnf_qat_w4a16` at ALL 3 scales—still fitting comfortably inside **ONE 24h G4 VM** (`~17.3–19.4 hr` all-G4)!

### T2-A — Clean 8B MCP & GUI PSD (Fixed Untied `lm_head` Chunked QAT + `--lr-8b-safeguard` + Real 3-Slice Latency)
- **Exact Commands (G4):**
  ```bash
  python3 scripts/remote_run_batch3.py \
    --mode task --task qwen3_8b_mcp_psd \
    --out-dir /content/psd_phase4b_remediation/batch3_clean \
    --ckpt-dir /content/psd_phase4b_remediation/ckpts_batch3 \
    --device cuda --gc-3c-only --qat-mode bf16_sr_full --lr-8b-safeguard --resume

  python3 scripts/remote_run_batch3.py \
    --mode task --task qwen3_8b_gui_psd \
    --out-dir /content/psd_phase4b_remediation/batch3_clean \
    --ckpt-dir /content/psd_phase4b_remediation/ckpts_batch3 \
    --device cuda --gc-3c-only --qat-mode bf16_sr_full --lr-8b-safeguard --resume
  ```
- **Realistic Wall-Clock & CU Estimate (G4):** `~2.0–2.25 hr` each × 2 = **`~4.0–4.5 hr` (`49.4–55.6 CU`)**.

### T2-B — Fair Full-Parameter `ar_gbnf_qat_w4a16` on 8B MCP & GUI (with `--lr-8b-safeguard`)
- **Exact Command (G4):**
  ```bash
  python3 scripts/remote_run_remediation.py \
    --mode fair_ar_qat_mcp_gui \
    --tasks qwen3_8b_mcp_ar_qat,qwen3_8b_gui_ar_qat \
    --out-dir /content/psd_phase4b_remediation \
    --device cuda --gc-3c-only --lr-8b-safeguard --resume
  ```
- **Realistic Wall-Clock & CU Estimate (G4):** `~1.35–1.55 hr` each × 2 = **`~2.7–3.1 hr` (`33.3–38.3 CU`)**.

### T2-C — Fair Full-Parameter `ar_gbnf_qat_w4a16` on 0.3B MCP & GUI
- **Resolves:** Closes the 0.3B `AR+GBNF` QAT cell (where 4-bit PTQ hits `AR+GBNF` hardest and reviewers directly ask whether AR QAT closes the gap).
- **Exact Command (G4 or L4):**
  ```bash
  python3 scripts/remote_run_remediation.py \
    --mode fair_ar_qat_mcp_gui \
    --tasks mnn_pocket_03b_mcp_ar_qat,mnn_pocket_03b_gui_ar_qat \
    --out-dir /content/psd_phase4b_remediation \
    --device cuda --resume
  ```
- **Realistic Wall-Clock & CU Estimate:** **`~0.3 hr` on G4 (`3.7 CU`)** or **`~0.6 hr` on L4 (`1.6 CU`)**.

---

## 5. A100-40GB Adaptive Fallback (0.3B + 4B Spotless, ~10–11.5 hr / ~95–110 CU)

If a 96 GB G4 or 80 GB H100 VM is temporarily unavailable, the entire **0.3B + 4B spotless suite** (Official BFCL v4 `0.3B + 4B`, all 13 Batch 1 `0.3B` MCP/GUI + A2/A3/A4 ablations, fair `0.3B` AR QAT, clean `4B` MCP/GUI PSD, and fair `4B` MCP/GUI AR QAT) runs safely on a **single fresh NVIDIA A100-40GB** with **~34–36 GB peak VRAM and ZERO OOM** using cached-teacher Self-OPD + `BF16StochasticAdamW` + row-chunked `W4A16STELinear` + Stage-3C gradient checkpointing (`--qat-mode bf16_sr_full --gc-3c-only`).

> **Auto-Detection & OOM Safety:** On `< 60 GB` CUDA GPUs (e.g., A100-40GB), `--qat-mode auto` in BOTH `scripts/remote_run_batch2.py` and `scripts/remote_run_official_bfcl.py` automatically selects `bf16_sr_full` + Stage-3C gradient checkpointing for `4B` (while preserving FP32 `standard` on `>= 60 GB` G4/H100 GPUs for Tier 1 / Tier 2). Passing `--qat-mode bf16_sr_full --gc-3c-only` explicitly below makes the memory budget deterministic and self-documenting. *(Note: `8B` runs still require a `>= 80 GB` GPU such as G4-96GB or H100-80GB.)*

### A100-A — Clean Official BFCL v4 (`0.3B + 4B`) + Fair `ar_gbnf_qat_w4a16` + 3-Slice Latency
```bash
# 0.3B Official BFCL v4 (standard FP32 AdamW QAT; ~0.9 hr)
python3 scripts/remote_run_remediation.py \
  --mode bfcl_clean \
  --scales 0.3b \
  --out-dir /content/psd_phase4b_remediation \
  --device cuda \
  --resume

# 4B Official BFCL v4 (bf16_sr_full + gc_3c_only for BOTH PSD & AR QAT; ~34-36 GB peak VRAM; ~2.0-2.3 hr)
python3 scripts/remote_run_remediation.py \
  --mode bfcl_clean \
  --scales 4b \
  --out-dir /content/psd_phase4b_remediation \
  --device cuda \
  --qat-mode bf16_sr_full \
  --gc-3c-only \
  --resume
```
- **Estimate (A100-40GB):** **`~2.9–3.2 hr` (`~27–31 CU`)**.

### A100-B — Clean Same-GPU `0.3B` Batch 1 (All 13 MCP/GUI + A2/A3/A4) + Fair `0.3B` AR QAT
```bash
# 1. All 13 Batch 1 0.3B tasks (MCP, GUI, A2, A3, A4) with synchronized 3-slice latency (~2.1-2.4 hr)
python3 scripts/remote_run_batch1.py \
  --mode all \
  --out-dir /content/psd_phase4b_remediation/batch1_clean \
  --ckpt-dir /content/psd_phase4b_remediation/ckpts_batch1 \
  --device cuda \
  --resume

# 2. Fair full-parameter 0.3B MCP & GUI AR+GBNF QAT (~0.35 hr)
python3 scripts/remote_run_remediation.py \
  --mode fair_ar_qat_mcp_gui \
  --tasks mnn_pocket_03b_mcp_ar_qat,mnn_pocket_03b_gui_ar_qat \
  --out-dir /content/psd_phase4b_remediation \
  --device cuda \
  --resume
```
- **Estimate (A100-40GB):** **`~2.5–2.8 hr` (`~24–27 CU`)**.

### A100-C — Clean `4B` MCP & GUI PSD + Fair `4B` AR QAT (`~34–36 GB` Peak VRAM, ZERO OOM)
```bash
# 1. Clean 4B MCP & GUI PSD (bf16_sr_full + gc_3c_only -> ~34-36 GB peak VRAM; ~1.2-1.35 hr each)
python3 scripts/remote_run_batch2.py \
  --mode task --task qwen3_4b_mcp_psd \
  --out-dir /content/psd_phase4b_remediation/batch2_clean \
  --ckpt-dir /content/psd_phase4b_remediation/ckpts_batch2 \
  --device cuda \
  --qat-mode bf16_sr_full \
  --gc-3c-only \
  --resume

python3 scripts/remote_run_batch2.py \
  --mode task --task qwen3_4b_gui_psd \
  --out-dir /content/psd_phase4b_remediation/batch2_clean \
  --ckpt-dir /content/psd_phase4b_remediation/ckpts_batch2 \
  --device cuda \
  --qat-mode bf16_sr_full \
  --gc-3c-only \
  --resume

# 2. Fair 4B MCP & GUI AR+GBNF QAT (bf16_sr_full + gc_3c_only -> ~34 GB peak VRAM; ~1.1-1.35 hr each)
python3 scripts/remote_run_remediation.py \
  --mode fair_ar_qat_mcp_gui \
  --tasks qwen3_4b_mcp_ar_qat,qwen3_4b_gui_ar_qat \
  --out-dir /content/psd_phase4b_remediation \
  --device cuda \
  --qat-mode bf16_sr_full \
  --gc-3c-only \
  --resume
```
- **Estimate (A100-40GB):** **`~4.6–5.5 hr` (`~44–52 CU`)**.
- **A100-40GB Adaptive Fallback Total (`0.3B + 4B` Spotless):** **`~10.0–11.5 hr` (`~95–110 CU`)**.

---

## 6. Summary Budget Comparison (Fresh Empty 24h VM — Zero Fake Reuse)

| Tier / Campaign | Scope | Hardware | Realistic Wall Time | Realistic CU (`G4 12.35` / `L4 2.73`) | Hard Stop Cap (`1.15×`) |
|---|---|---|---:|---:|---:|
| **T1-A** | Clean Official BFCL v4 (`0.3B+4B+8B`) + fair `ar_gbnf_qat_w4a16` + 3-slice latency | G4 (or L4 `0.3B`) | `4.8–5.3 hr` | `59.3–65.5 CU` (`53–58` hybrid) | `75 CU` |
| **T1-B** | Clean same-GPU `0.3B` MCP/GUI + A2/A3/A4 ablations | G4 / L4 | `1.8–2.1 hr` G4 (`5.0–5.5 hr` L4) | `22.2–25.9 CU` G4 (`13.7–15.0` L4) | `30 CU` |
| **T1-C** | Clean `4B` MCP/GUI PSD + fair `4B` `ar_gbnf_qat_w4a16` + 3-slice latency | G4 | `3.7–4.1 hr` | `45.7–50.6 CU` | `58 CU` |
| **TIER 1 TOTAL (Core arXiv Must-Run)** | **BFCL `0.3B/4B/8B` + Clean `0.3B` Ablations + Clean Fair `4B` MCP/GUI** | **Single 24h G4 (or G4+L4)** | **`10.3–11.5 hr` all-G4** | **`127–142 CU` all-G4 (`119–131` hybrid)** | **`163 CU`** |
| **T2-A** | Clean `8B` MCP/GUI PSD (chunked `lm_head` QAT + `--lr-8b-safeguard`) | G4 | `4.0–4.5 hr` | `49.4–55.6 CU` | `64 CU` |
| **T2-B** | Fair `8B` MCP/GUI `ar_gbnf_qat_w4a16` (with `--lr-8b-safeguard`) | G4 | `2.7–3.1 hr` | `33.3–38.3 CU` | `44 CU` |
| **T2-C** | Fair `0.3B` MCP/GUI `ar_gbnf_qat_w4a16` | G4 / L4 | `0.3 hr` G4 (`0.6 hr` L4) | `3.7 CU` G4 (`1.6` L4) | `5 CU` |
| **TIER 2 TOTAL (Full Top-Venue Spotless)** | **Tier 1 + Clean `8B` MCP/GUI + Fair `0.3B` AR QAT** | **Single 24h G4 (or G4+L4)** | **`17.3–19.4 hr` all-G4** | **`214–240 CU` all-G4 (`203–227` hybrid)** | **`275 CU`** |
| **A100-40GB FALLBACK (`0.3B + 4B` Spotless)** | **BFCL `0.3B/4B` + Clean `0.3B` Batch 1 + Fair `0.3B` AR QAT + Clean Fair `4B` MCP/GUI (`bf16_sr_full`)** | **Single A100-40GB (`~9.5 CU/hr`)** | **`10.0–11.5 hr`** | **`95–110 CU`** | **`126 CU`** |

*(Optional Post-Tier-2 Extras if requested separately: `Opt-A` multi-seed `seed=42,100,2026` on 0.3B L4 `~8.2 CU`; `Opt-B` real packed INT4 CUDA Marlin/AWQ/TorchAO latency benchmark on 8B G4 `~3.1 CU`.)*

---

## 7. Exact Zero-GPU Paper Rewrite Checklist (Execute Before Any arXiv / Venue Submission)

Every item below maps 1-to-1 to the independent audit reports and requires **zero GPU** once Phase 4B JSONs are pulled:

### Critical Items (`C1`–`C4`)
- [ ] **C1 (Official BFCL v4 Clean Results):** Replace all Phase 2D BFCL numbers in `paper/tables/tab_official_bfcl.tex`, `paper/figures/fig6_official_bfcl.pdf`, `paper/tables/generated_macros.tex`, `paper/main.tex`, `paper/sections/01_introduction.tex`, and `paper/sections/06_results.tex` with T1-A leak-free results (zero `bfcl_category=` in prompts). Remove all claims of "100.00% `irrelevance` abstention" unless genuinely reproduced without category context. Note in a footnote the 2 upstream Berkeley BFCL v4 schema-contradiction samples (`live_multiple_862-181-3`, `live_multiple_964-207-0`; oracle AST ceiling `1,891/1,893 = 99.89%`, P2-1).
- [ ] **C2 (Transparent 3-Slice Latency Reporting — Zero p50 Cherry-Picking):**
  - Update `paper/main.tex` (Abstract), `paper/sections/01_introduction.tex`, `paper/sections/06_results.tex`, `paper/tables/tab_main_cross_domain.tex`, `paper/tables/tab_official_bfcl.tex`, and `Fig 6` to report **three explicit latency slices**: (a) `exec_matched_catalog` (`cold/warm p50 & p95`, Stage-2 `> 0 ms`), (b) `abstain_early_exit` (PSD Stage-1 early exit vs AR decoding `ABSTAIN`), and (c) `overall_natural` (unmodified per-sample catalogs).
  - Delete all blanket p50 speedup claims that conflated early-exit abstention (`stage2=0 ms`) with full Stage-2 execution; explicitly disclose where PSD is faster (e.g., GUI short Stage-2 tokens & abstain early exit) vs parity/slower on long multi-call Stage-2 execution.
- [ ] **C3 (Explicit Simulated Fake-Quantized BF16 Disclosure):**
  - In `paper/sections/05_experimental_setup.tex`, `paper/sections/06_results.tex` (table footnotes), and `paper/sections/08_limitations_conclusion.tex`: explicitly state that **only Benchmark #1 (Apple Silicon MLX)** uses real packed 4-bit weights (`quantization_backend="real_int4_mlx"`, `is_real_int4_kernel=True`, `169.14 MB` disk, `382–396 MB` RSS), whereas **Benchmarks #2–#4 (CUDA)** evaluate **simulated fake-quantized W4A16 in BF16 compute** (`quantization_backend="simulated_bf16_fake_quant"`, `is_real_int4_kernel=False`) measuring quantization accuracy only, not packed INT4 GEMM speedup or VRAM reduction.
- [ ] **C4 (Fair QAT Comparison & Recalibrated Narratives):**
  - Add `ar_gbnf_qat_w4a16` rows from T1-A, T1-C, T2-B, and T2-C to `tab_main_cross_domain.tex` and `tab_official_bfcl.tex` so 4-bit PSD QAT is compared apples-to-apples against 4-bit full-parameter AR+GBNF QAT (same Stage-3C epoch budget, LR, and CF data).
  - Disclose explicitly in `05_experimental_setup.tex` that Stage 3C unfreezes 100% of backbone weights (unlike LoRA-only BF16/PTQ).
  - Recalibrate the **Quantization Asymmetry** thesis in `paper/main.tex` and `01_introduction.tex`: state honestly that unconstrained / ultra-small (0.3B) AR models suffer severe entity hallucination under 4-bit PTQ, whereas strong Trie-constrained 4B/8B `AR+GBNF` exhibits minimal W4A16 PTQ drop, and Stage-3C Self-OPD QAT is a **necessary component** to stabilize PSD's external heads and routing boundaries under 4-bit quantization.
  - Retract the double-standard "4B leapfrogs 8B on both MCP & GUI" framing; compare strictly within matched precision regimes (`BF16 vs BF16`, `4-bit QAT vs 4-bit QAT`).

### Major Weaknesses (`M1`–`M6`) & Dataset Disclosures (`P2-4`)
- [ ] **M1 (Single Seed, Hardware Parity & Synthetic Escalate Structure):** Explicitly report single-seed (`seed=42`) scope, replace cross-card `0.3B GUI` latency (L4 vs G4) with same-GPU T1-B latency, and transparently disclose the 2-template `escalate` structure in synthetic MCP/GUI stress suites (including GUI `te_gui_esc_ambig` `(unspecified section)` phrasing) and BFCL `parallel_multiple` natural multi-slot density (`91.5%` having `target_slot[0]==0`, P2-4).
- [ ] **M2 (0.3B Legacy `top1_top2` Architecture Disclosure):** Footnote/mark `0.3B` MCP/GUI rows in `tab_main_cross_domain.tex` and `Fig 5` as using `top1_top2` margin (`bottleneck=28`, `epochs=(3,2,2)`) vs `boundary` margin (`bottleneck=32`, `epochs=(2,2,1)`) on 4B/8B.
- [ ] **M3 (Benchmark #1 Transparency):** In `tab_diagnosis_r2.tex` & `06_results.tex`, clarify explicitly that Pointer Head `96.7%` is Stage-1 entity-selection accuracy (not full E2E), report Round 3 both `e2e_raw` (`91.67%` / `95.00%`) and `e2e_decoder_fixed` (`95.00%` / `98.33%`) with explanation of the decoder fix, disclose domain-specific `use_pinyin_channel=true` in private edge companion runtime, and note that provisional `eval_500` has `all_redlines_passed=false` (V3-4 safety & V3-5 `0.6% > 0.5%` calibration redline).
- [ ] **M4 (`+72.6 pp` Labeled Sentinels JSON Provenance):** Either archive the raw bare-vs-labeled sentinel `results_summary.json` under `experiments/batch1_03b/` or demote `+72.6 pp` out of the Abstract headline to a diagnostic note in Section 6.
- [ ] **M5 (Reference Python Masking & Fast KV Clone):** Clarify in `05_experimental_setup.tex` and `08_limitations_conclusion.tex` that both PSD Stage 2 and `AR+GBNF` use a pure-Python token-pool masking reference implementation (not C++/GPU precompiled XGrammar/FACT FSM kernels), and note the lightweight tensor-only `DynamicCache` clone replacing `copy.deepcopy`.
- [ ] **M6 (Official BFCL AST Checker Provenance):** Explicitly report `checker_backend` and the verified offline parity report from `/tmp/bfcl_official_venv` (`bfcl-eval==2026.3.23`, `100.00%` agreement / `0` disagreements against `builtin_ast_checker`) in `05_experimental_setup.tex` and `tab_official_bfcl.tex`.

### Minor Polish (`P1`–`P3`)
- [ ] **P1 (Scope Claims):** Replace `"makes zero assumptions about prefix modality"` in `08_limitations_conclusion.tex` with `"operates over causal hidden states without modifying backbone attention, though native vision-language prefix tokens remain empirically untested"`, and add single-backbone-family (`Qwen3`-only; Llama-3/Gemma-3 pending) to Limitations.
- [ ] **P2 (Calibration Grid & Policy Sensitivity):** Document the widened `[0.05, 10.0]` (`241`-point log-spaced) temperature scaling grid (eliminating boundary clamping at `0.25` / `4.0`) and add `PointerSelectionPolicy` grid sensitivity notes to the Appendix.
- [ ] **P3 (2026 Preprints & Blog Citations):** Re-verify every 2026 arXiv preprint and `patil2025bfcl` publication metadata per `paper/CITATION_AUDIT.md`, and frame software blog references (`geminidecision2026`, `jaredpalmer2026kev`) as industrial motivation rather than peer-reviewed baselines.

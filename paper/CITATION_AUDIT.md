# Citation Audit Report (`paper/references.bib`)

- **Audit Dates:** 2026-12-16 (initial) and 2026-12-20 (`v1.0_Clean_03B_4B` late-2026 scoop-defense update)
- **Verification Sources:** Live arXiv Atom API (`https://export.arxiv.org/api/query`), `arxiv.org`, Cloudflare official release announcements, and ICML 2025 / PMLR proceedings search.
- **Scope:** All 27 BibTeX entries in `paper/references.bib`, including 6 newly verified late-2026 neighbors (`systemx2026`, `clef2026`, `constrainttax2026slm`, `constrainttax2026tool`, `dccd2026`, `recache2026`).

## Summary of Findings

1. **100% Live Metadata Verification:** Every arXiv preprint entry was verified directly against the live `export.arxiv.org` Atom XML API with exact titles, publication dates, and full author lists.
2. **Industrial Software / Model Releases Framed Explicitly (`P3`):** `geminidecision2026`, `jaredpalmer2026kev`, and `clef2026` are tagged as `@misc` industrial software/model releases and framed in the manuscript strictly as industrial context and architectural motivation rather than peer-reviewed baselines.
3. **Late-2026 Scoop-Defense Verification (2026-12-20):**
   - **`systemx2026` (`arXiv:2610.25456v1`, 2026-10-18):** Verified exact title (*"System X: An LLM Decision Model That Replies from Its Own KV Cache"*) and authors (*Syed Usama Khalid Bukhari, Syed Safwan Khalid, Muhammad Aamir*). Contrasted via dedicated structured feature-comparison table (`Table 1` / `tab_systemx_comparison.tex`).
   - **`clef2026` (Cloudflare, Oct 2026):** Verified official Cloudflare blog releases (`blog.cloudflare.com/clef-decision-models/`, `blog.cloudflare.com/clef-faster-cheaper-multimodal/`) and Apache-2.0 Hugging Face releases (`Cloudflare/clef`, `Cloudflare/clef-flash`, `Cloudflare/clef-omni`).
   - **`constrainttax2026slm` (`arXiv:2605.26128v1`, 2026-05-20)** & **`constrainttax2026tool` (`arXiv:2606.25605v1`, 2026-06-24):** Verified exact titles and authors on live arXiv API.
   - **`dccd2026` (`arXiv:2603.03305v2`, 2026-02-08):** Verified exact title and authors (*Avinash Reddy, Thayne T. Walker, James S. Ide, Amrit Singh Bedi*).
   - **`recache2026` (`arXiv:2608.19662v1`, 2026-08-20):** Verified exact title and authors (*Yichu Fang, Sitong Wei, Haozhe Hu, Xiaoyu Shen*).
   - **`opdlowbit2026` (`arXiv:2609.26708v1`) & `guijev2026` (`arXiv:2611.35786v2`):** Re-verified on live arXiv API on 2026-12-20.

## Per-Entry Verification Table

| BibTeX Key | arXiv ID / Venue | Exact Verified Title | Published / Year | Verification Method | Status |
|---|---|---|---|---|---|
| `vinyals2015pointer` | `1506.03134v2` (NeurIPS 2015) | Pointer Networks | 2015-06-09 | Live `export.arxiv.org` API | **VERIFIED** |
| `guo2017calibration` | `1706.04599v2` (ICML 2017) | On Calibration of Modern Neural Networks | 2017-06-14 | Live `export.arxiv.org` API | **VERIFIED** |
| `dong2024xgrammar` | `2411.15100v3` | XGrammar: Flexible and Efficient Structured Generation Engine for Large Language Models | 2024-11-22 | Live `export.arxiv.org` API | **VERIFIED** |
| `patil2025bfcl` | ICML 2025 (PMLR) | The Berkeley Function Calling Leaderboard (BFCL): From Tool Use to Agentic Evaluation of Large Language Models | 2025 | `mlr.press` / `openreview.net` | **VERIFIED** |
| `systemx2026` | `2610.25456v1` | System X: An LLM Decision Model That Replies from Its Own KV Cache | 2026-10-18 | Live `export.arxiv.org` API (2026-12-20) | **VERIFIED** |
| `fastmodels2026` | `2610.02267v1` | Fast Models, Slow Evidence: A Paired and Self-Audited Evaluation of System-1 Decision Models for LLM Agent Harnesses | 2026-10-01 | Live `export.arxiv.org` API | **VERIFIED** |
| `decisionmodels2026` | `2611.32368v2` | Decision Models: An Introduction and Capability Evaluation | 2026-11-24 | Live `export.arxiv.org` API | **VERIFIED** |
| `guijev2026` | `2611.35786v2` | GUI-JEV: Grounded Action Selection for Fast GUI Automation | 2026-11-26 | Live `export.arxiv.org` API (2026-12-20) | **VERIFIED** |
| `geminidecision2026` | Industrial Release | Gemini Decision 2 and the Gemini Decisions API | 2026-12 | Official Google AI docs (`@misc`) | **VERIFIED** |
| `jaredpalmer2026kev` | Industrial Release | Kev: Open-Weight Single-Pass Decision Models | 2026 | GitHub/HF `jaredpalmer/kev` (`@misc`) | **VERIFIED** |
| `clef2026` | Industrial Release | Clef, Clef-Flash, and Clef-Omni: Open-Weight Multimodal Decision Models | 2026-10 | Official Cloudflare blog & HF (`@misc`) | **VERIFIED** |
| `constrainttax2026slm` | `2605.26128v1` | The Constraint Tax: Measuring Validity-Correctness Tradeoffs in Structured Outputs for Small Language Models | 2026-05-20 | Live `export.arxiv.org` API (2026-12-20) | **VERIFIED** |
| `constrainttax2026tool` | `2606.25605v1` | Constraint Tax in Open-Weight LLMs: An Empirical Study of Tool Calling Suppression Under Structured Output Constraints | 2026-06-24 | Live `export.arxiv.org` API (2026-12-20) | **VERIFIED** |
| `dccd2026` | `2603.03305v2` | The Hidden Cost of Structured Generation in LLMs: Draft-Conditioned Constrained Decoding | 2026-02-08 | Live `export.arxiv.org` API (2026-12-20) | **VERIFIED** |
| `ptcdecoder2026` | `2609.30836v1` | PTC-Decoder: Towards Intelligent SLMs on Offline Resource-Constrained Edge Devices | 2026-09-25 | Live `export.arxiv.org` API | **VERIFIED** |
| `fact2026` | `2612.09790v1` | FACT: High-throughput Constrained Decoding for Agent Function Call Serving via GPU Acceleration | 2026-12-06 | Live `export.arxiv.org` API | **VERIFIED** |
| `simpletool2026` | `2603.00030v1` | SimpleTool: Parallel Decoding for Real-Time LLM Function Calling | 2026-02-04 | Live `export.arxiv.org` API | **VERIFIED** |
| `recache2026` | `2608.19662v1` | ReCache: Efficient KV Cache Reuse and Compression for Tool-Augmented LLM Agents | 2026-08-20 | Live `export.arxiv.org` API (2026-12-20) | **VERIFIED** |
| `toolprune2026` | `2612.12523v1` | Tool-Prune: Calibrated Schema Pruning, Sub-Millisecond Offline Quantized Retrieval, and Confidence-Gated Tool Routing for AI Agents | 2026-12-08 | Live `export.arxiv.org` API | **VERIFIED** |
| `ucci2026` | `2605.18796v1` | UCCI: Calibrated Uncertainty for Cost-Optimal LLM Cascade Routing | 2026-05-11 | Live `export.arxiv.org` API | **VERIFIED** |
| `mice2025` | `2504.20168v1` | MICE for CATs: Model-Internal Confidence Estimation for Calibrating Agents with Tools | 2025-04-28 | Live `export.arxiv.org` API | **VERIFIED** |
| `prefillrouting2026` | `2603.20895v3` | LLM Router: Rethinking Routing with Prefill Activations | 2026-03-21 | Live `export.arxiv.org` API | **VERIFIED** |
| `opdlowbit2026` | `2609.26708v1` | Train Where the Quantized Model Goes: On-Policy Distillation for Low-Bit Reasoning | 2026-09-22 | Live `export.arxiv.org` API (2026-12-20) | **VERIFIED** |
| `onlineqat2026` | `2610.09346v1` | OnlineQAT: On-Policy Distillation for Ultra-Low-Bit Large Language Models | 2026-10-07 | Live `export.arxiv.org` API | **VERIFIED** |
| `steerdistill2026` | `2611.13410v1` | SteerDistill: Quantizing LLM Agents via Closed-Loop Teacher Steering | 2026-11-10 | Live `export.arxiv.org` API | **VERIFIED** |
| `mcpbench2025` | `2508.20453v1` | MCP-Bench: Benchmarking Tool-Using LLM Agents with Complex Real-World Tasks via MCP Servers | 2025-08-28 | Live `export.arxiv.org` API | **VERIFIED** |
| `mcpatlas2026` | `2602.00933v3` | MCP-Atlas: A Large-Scale Benchmark for Tool-Use Competency with Real MCP Servers | 2026-01-31 | Live `export.arxiv.org` API | **VERIFIED** |

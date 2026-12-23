# Citation Audit Report (`paper/references.bib`)

- **Audit Dates:** 2026-12-16, 2026-12-20, 2026-12-22, and 2026-12-23 (venue check)
- **Verification Sources:** Live arXiv Atom API (`https://export.arxiv.org/api/query`), `arxiv.org`, Cloudflare official release announcements, and ICML 2025 / ICLR 2025–2026 / ACL 2026 / EMNLP 2026 proceedings metadata.
- **Venue check (2026-12-23):** Each arXiv-only entry was searched for a peer-reviewed venue. Entries updated: `dong2024xgrammar` (MLSys 2025), `feng2024binding` (ICLR 2024), `mice2025` (NAACL 2025, ACL Anthology `2025.naacl-long.615`), `dccd2026` and `simpletool2026` (ICML 2026), `prefillrouting2026` (COLM 2026). `mcpbench2025` appears only at a NeurIPS 2025 workshop and stays an arXiv entry. Entries without a verified venue remain arXiv preprints. `fastmodels2026` and `toolprune2026` (single-author Oct–Dec 2026 preprints without a claim-carrying comparison) were removed from the bibliography and the manuscript.
- **Scope:** All 40 BibTeX entries in `paper/references.bib` (including the 2023–Dec 2026 anchors: `sharedkvbt2026`, `smallheads2026`, `llmasjev2026`, `rev2026`, `toolgen2025`, `toolsense2026`, `hybridgentag2026`, `schemafill2026`, `gaad2026`, `chavan2026semanticgap`, `hu2026eligibility`, `ye2026fcuq`, `sabeval2026`, `limit2026`, `feng2024binding`).

## Summary of Findings

1. **Metadata check:** Each arXiv entry was checked against the live `export.arxiv.org` Atom XML API for title, publication date, and author list.
2. **Industrial releases:** `geminidecision2026`, `jaredpalmer2026kev`, and `clef2026` are `@misc` software or model releases and are cited as industrial context, not as peer-reviewed baselines.
3. **Late-2026 concurrent-work check (2026-12-20):**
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
| `dong2024xgrammar` | `2411.15100v3` (MLSys 2025) | XGrammar: Flexible and Efficient Structured Generation Engine for Large Language Models | 2024-11-22 | Live `export.arxiv.org` API | **VERIFIED** |
| `patil2025bfcl` | ICML 2025 (PMLR) | The Berkeley Function Calling Leaderboard (BFCL): From Tool Use to Agentic Evaluation of Large Language Models | 2025 | `mlr.press` / `openreview.net` | **VERIFIED** |
| `systemx2026` | `2610.25456v1` | System X: An LLM Decision Model That Replies from Its Own KV Cache | 2026-10-18 | Live `export.arxiv.org` API (2026-12-20) | **VERIFIED** |
| `decisionmodels2026` | `2611.32368v2` | Decision Models: An Introduction and Capability Evaluation | 2026-11-24 | Live `export.arxiv.org` API | **VERIFIED** |
| `guijev2026` | `2611.35786v2` | GUI-JEV: Grounded Action Selection for Fast GUI Automation | 2026-11-26 | Live `export.arxiv.org` API (2026-12-20) | **VERIFIED** |
| `geminidecision2026` | Industrial Release | Gemini Decision 2 and the Gemini Decisions API | 2026-12 | Official docs, `https://aistudio.google.com/docs/decisions-api` (`@misc`) | **VERIFIED** |
| `jaredpalmer2026kev` | Industrial Release | Kev: Open-Weight Single-Pass Decision Models | 2026 | GitHub/HF `jaredpalmer/kev` (`@misc`) | **VERIFIED** |
| `clef2026` | Industrial Release | Clef, Clef-Flash, and Clef-Omni: Open-Weight Multimodal Decision Models | 2026-10 | Official Cloudflare blog & HF (`@misc`) | **VERIFIED** |
| `constrainttax2026slm` | `2605.26128v1` | The Constraint Tax: Measuring Validity-Correctness Tradeoffs in Structured Outputs for Small Language Models | 2026-05-20 | Live `export.arxiv.org` API (2026-12-20) | **VERIFIED** |
| `constrainttax2026tool` | `2606.25605v1` | Constraint Tax in Open-Weight LLMs: An Empirical Study of Tool Calling Suppression Under Structured Output Constraints | 2026-06-24 | Live `export.arxiv.org` API (2026-12-20) | **VERIFIED** |
| `dccd2026` | `2603.03305v2` (ICML 2026) | The Hidden Cost of Structured Generation in LLMs: Draft-Conditioned Constrained Decoding | 2026-02-08 | Live `export.arxiv.org` API (2026-12-20) | **VERIFIED** |
| `ptcdecoder2026` | `2609.30836v1` | PTC-Decoder: Towards Intelligent SLMs on Offline Resource-Constrained Edge Devices | 2026-09-25 | Live `export.arxiv.org` API | **VERIFIED** |
| `fact2026` | `2612.09790v1` | FACT: High-throughput Constrained Decoding for Agent Function Call Serving via GPU Acceleration | 2026-12-06 | Live `export.arxiv.org` API | **VERIFIED** |
| `simpletool2026` | `2603.00030v1` (ICML 2026) | SimpleTool: Parallel Decoding for Real-Time LLM Function Calling | 2026-02-04 | Live `export.arxiv.org` API | **VERIFIED** |
| `recache2026` | `2608.19662v1` | ReCache: Efficient KV Cache Reuse and Compression for Tool-Augmented LLM Agents | 2026-08-20 | Live `export.arxiv.org` API (2026-12-20) | **VERIFIED** |
| `ucci2026` | `2605.18796v1` | UCCI: Calibrated Uncertainty for Cost-Optimal LLM Cascade Routing | 2026-05-11 | Live `export.arxiv.org` API | **VERIFIED** |
| `mice2025` | `2504.20168v1` (NAACL 2025) | MICE for CATs: Model-Internal Confidence Estimation for Calibrating Agents with Tools | 2025-04-28 | Live `export.arxiv.org` API | **VERIFIED** |
| `prefillrouting2026` | `2603.20895v3` (COLM 2026) | LLM Router: Rethinking Routing with Prefill Activations | 2026-03-21 | Live `export.arxiv.org` API | **VERIFIED** |
| `opdlowbit2026` | `2609.26708v1` | Train Where the Quantized Model Goes: On-Policy Distillation for Low-Bit Reasoning | 2026-09-22 | Live `export.arxiv.org` API (2026-12-20) | **VERIFIED** |
| `onlineqat2026` | `2610.09346v1` | OnlineQAT: On-Policy Distillation for Ultra-Low-Bit Large Language Models | 2026-10-07 | Live `export.arxiv.org` API | **VERIFIED** |
| `steerdistill2026` | `2611.13410v1` | SteerDistill: Quantizing LLM Agents via Closed-Loop Teacher Steering | 2026-11-10 | Live `export.arxiv.org` API | **VERIFIED** |
| `mcpbench2025` | `2508.20453v1` | MCP-Bench: Benchmarking Tool-Using LLM Agents with Complex Real-World Tasks via MCP Servers | 2025-08-28 | Live `export.arxiv.org` API | **VERIFIED** |
| `mcpatlas2026` | `2602.00933v3` | MCP-Atlas: A Large-Scale Benchmark for Tool-Use Competency with Real MCP Servers | 2026-01-31 | Live `export.arxiv.org` API | **VERIFIED** |
| `sharedkvbt2026` | `2610.07327v1` | SharedKV-BT: Node-Local Typed Decisions for Behavior-Tree Agents | 2026-10-05 | Live `export.arxiv.org` API (2026-12-22) | **VERIFIED** |
| `smallheads2026` | `2611.15592v5` | Small Heads, Strong Decisions: A Controlled Study of Typed-Decision Models | 2026-11-11 | Live `export.arxiv.org` API (2026-12-22) | **VERIFIED** |
| `llmasjev2026` | `2610.02076v3` | LLM-as-Jev: LLMs Are Already Jev-Style Decision Models -- When and How to Fine-Tune Them | 2026-10-01 | Live `export.arxiv.org` API (2026-12-22) | **VERIFIED** |
| `rev2026` | `2612.17970v1` | Removing Position Bias in Decision Models | 2026-12-11 | Live `export.arxiv.org` API (2026-12-22) | **VERIFIED** |
| `toolgen2025` | `2410.03439v3` (ICLR 2025) | ToolGen: Unified Tool Retrieval and Calling via Generation | 2024-10-04 / 2025 | Live `export.arxiv.org` API (2026-12-22) | **VERIFIED** |
| `toolsense2026` | `2606.12451v2` (EMNLP 2026 Findings) | ToolSense: A Diagnostic Framework for Auditing Parametric Tool Knowledge in LLMs | 2026-06-04 / 2026 | Live `export.arxiv.org` API (2026-12-22) | **VERIFIED** |
| `hybridgentag2026` | `2610.21329v1` (EMNLP 2026 Industry) | Hybrid Generative-Tagging Decoding for Efficient Product Attribute-Value Extraction | 2026-10-15 / 2026 | Live `export.arxiv.org` API (2026-12-22) | **VERIFIED** |
| `schemafill2026` | `2610.07086v1` | SchemaFill: Efficient LLM Tool Calling via Slot-Parallel Speculative Decoding | 2026-10-05 | Live `export.arxiv.org` API (2026-12-22) | **VERIFIED** |
| `gaad2026` | `2611.28349v3` | Grammar-as-a-Drafter: More Tokens per Speculative Decoding Step on Grammar-Constrained Structured Outputs | 2026-11-20 | Live `export.arxiv.org` API (2026-12-22) | **VERIFIED** |
| `chavan2026semanticgap` | `2609.23742v1` | Constrained Decoding Eliminates Structural Failures in Small LLMs but Reveals a Scale-Dependent Semantic Gap | 2026-09-20 | Live `export.arxiv.org` API (2026-12-22) | **VERIFIED** |
| `hu2026eligibility` | `2610.00025v1` | Measuring the Microtask Eligibility Gap: When Is an Off-the-Shelf SLM Enough for an Agent Harness? | 2026-09-01 | Live `export.arxiv.org` API (2026-12-22) | **VERIFIED** |
| `ye2026fcuq` | `2604.22985v2` | Uncertainty Quantification for LLM Function-Calling | 2026-04-24 | Live `export.arxiv.org` API (2026-12-22) | **VERIFIED** |
| `sabeval2026` | `2604.11322v1` (ACL 2026 Main) | Do LLMs Know Tool Irrelevance? Demystifying Structural Alignment Bias in Tool Invocations | 2026-04-13 / 2026 | Live `export.arxiv.org` API (2026-12-22) | **VERIFIED** |
| `limit2026` | `2508.21038v2` (ICLR 2026) | On the Theoretical Limitations of Embedding-Based Retrieval | 2025-08-28 / 2026 | Live `export.arxiv.org` API (2026-12-22) | **VERIFIED** |
| `feng2024binding` | `2310.17191v2` (ICLR 2024) | How do Language Models Bind Entities in Context? | 2023-10-26 | Live `export.arxiv.org` API (2026-12-22) | **VERIFIED** |

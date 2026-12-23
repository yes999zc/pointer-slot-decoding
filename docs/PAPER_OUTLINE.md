# Paper Outline & Experimental Plan

## Working Title
**Pointer-Then-Slot: Bridging Decision Models and Constrained Decoding via Single-KV Causal Execution**

## Section Plan
1. **Introduction** — Why Pure Decision Models (cannot emit free arguments / multi-target heterogeneous actions) and Pure Constrained Decoding (near-neighbor prefix drift, position bias, 4-bit copy collapse) are complementary halves of one problem.
2. **Related Work** — Explicit comparison against:
   - *Decision / System-1 Models:* Gemini Decision 2 (Google Decisions API release), `jaredpalmer/kev` & Jev (software/model releases; see `paper/CITATION_AUDIT.md`), Decision Models capability evaluation (`arXiv:2611.32368`, Zhang & Qi — independent benchmark paper distinct from the Kev/Jev release), Fast Models, Slow Evidence (`arXiv:2610.02267`, evaluating Laya & Jev; verify exact permutation-flip figure from PDF before camera-ready), and GUI-JEV (`arXiv:2611.35786`, single-pass GUI grounded action selection).
   - *Constrained Tool Decoding:* PTC-Decoder (`arXiv:2609.30836`), FACT (`arXiv:2612.09790`), SimpleTool (`arXiv:2603.00030`).
   - *Routing & Calibration:* Tool-Prune (`arXiv:2612.12523`), UCCI (`arXiv:2605.18796`), MICE for CATs (`arXiv:2504.20168`), Prefill Routing (`arXiv:2603.20895`).
   - *Low-Bit Agent Distillation:* OPD Low-Bit (`arXiv:2609.26708`), OnlineQAT (`arXiv:2610.09346`), SteerDistill (`arXiv:2611.13410`).
3. **Empirical Diagnosis (Quantization Asymmetry & Near-Neighbor Collapse)** — Controlled comparison showing autoregressive + Trie hits `84.6%` near-neighbor errors and `3x` 4-bit hallucination spike, whereas pointer heads stay invariant under 4-bit.
4. **Method: Pointer-Slot Decoding (PSD)** — Causal ordering, `2 MB` pointer + margin-aware cascade MLP, Single-KV slot-bound decoding, Joint KL-anchored FT + Self-OPD QAT, Counterfactual permutation protocol.
5. **Cross-Domain & Multi-Scale Experimental Setup**
   - **Domains (3 Locked Benchmarks):**
     - **(1) Multi-Entity Device Control:** an edge home-automation runtime zero-leakage suite (read-only aggregate import; `eval_120` 10-tool + `eval_500` 17-tool).
     - **(2) Large / Near-Neighbor Tool Catalogs:** BFCL (ICML 2025) / MCP-Bench (`arXiv:2508.20453`) / MCP-Atlas (`arXiv:2602.00933`) tool + argument benchmarks.
     - **(3) GUI Grounding / UI Element Control:** DOM / Accessibility Tree element catalogs, explicitly contrasting with and extending pure-pointer *GUI-JEV* (`arXiv:2611.35786`) to free-argument UI actions (e.g., `type(...)`, `select(...)`, multi-step form slots).
   - **Scales:** Edge (`0.3B`, `0.8B`) + Mid-Size (`4B` / `7B-8B`).
6. **Main Results** — Accuracy, Near-Neighbor Confusion, Calibration (ECE/Brier, Automation @ <=5% risk), 3-Seed Permutation Flip Rate, End-to-End Latency & Memory.
7. **Ablation Study (4 Mandatory Axes)**
   - A1: Autoregressive+Trie vs. Pointer-Only (Kev/Jev) vs. Two-Stage PSD.
   - A2: Cascade MLP with/without `margin` & causal order (`Entity -> Route` vs `Route -> Entity`).
   - A3: Joint FT with/without Pointer-KL anchoring; PTQ vs. Self-OPD W4A16 QAT.
   - A4: Data with/without 25% counterfactual deletion pairs & candidate permutation.
8. **Limitations & Conclusion**

## Target Benchmark Matrix
| Variant | Accuracy | Near-Neighbor Err | Arg EM | 3-Seed Flip | ECE / Brier | 4-bit Drop |
|---|---|---|---|---|---|---|
| AR + Trie/GBNF | Baseline | High | Yes | High | Weak | Severe |
| Pointer-Only (Kev/Jev) | High (ID) | Low | N/A | Medium/Low | Calibrated | Minimal |
| **PSD (Ours, BF16 / W4A16)** | **High** | **Lowest** | **Yes** | **Lowest** | **Calibrated** | **Minimal** |

# Formal Methodology Specification

## 1. Scope & Generality
This methodology is intentionally decoupled from both **model scale** (targeting `0.3B` edge SLMs up to `7B-32B` server models) and **input modality** (text, transcribed audio, or multimodal prefixes mapped into a standard causal decoder backbone).

## 2. Single-Backbone Causal Ordering (No 2D Mask Hacks)
Given a dynamic candidate catalog $C = \{c_1, \dots, c_K\}$ (API tools, MCP schemas, smart-home entities, database tables, or code files) and user query $q$:
1. **Shared Prefix (`<|fim_prefix|>`):** Encodes catalog $C$ (cacheable across turns when static) followed by escaped query $q$.
2. **Entity/Candidate Selection Segment:** Candidate sentinel tokens ordered before routing tokens. Under standard causal attention, downstream routing states attend directly to candidate-matching activations without custom 2D block-causal masks or dual LoRA weights.
3. **Stage 1 Heads:**
   - **Multi-Label Pointer Head:** Computes normalized bilinear/RMS-stabilized compatibility scores over `[NONE, c_1, ..., c_K]`.
   - **Cascade Route/Tool MLP:** Consumes routing hidden state $h_d$, `p_NONE`, `max_p`, `margin = p_(1) - p_(2)`, hit count, and probability-weighted selected candidate hidden state.
4. **Stage 2 Slot-Bound Constrained Decoding:**
   - Executor fixes the selected slot IDs into an immutable prefix inside the same KV cache.
   - A finite-state / GBNF grammar constrains only the `6-20` remaining verb/argument tokens.

## 3. Quantization Asymmetry & Stabilization
Empirical observation (Round 2): 4-bit PTQ degrades **autoregressive exact string copying** (`3.33% -> 10.00%` hallucination) while leaving **latent pointer matching** intact (`96.7% -> 96.7%`).
- **Joint Finetuning:** $\mathcal{L} = \mathcal{L}_{\text{ptr}} + \mathcal{L}_{\text{cascade}} + \lambda_{\text{ar}} \mathcal{L}_{\text{AR}} + \lambda_{\text{kl}} D_{\text{KL}}(p_{\text{ptr}}^{\text{S1}} \| p_{\text{ptr}})$.
- **W4A16 Self-OPD QAT:** Stage-2 Top-$K$ reverse-KL distillation from the converged BF16 self-teacher keeps short slot decoding accurate under 4-bit weights.

## 4. Anti-Shortcut Data & Calibration Protocol
- **25% Counterfactual Candidate-Deletion Pairs:** Identical query paired with full catalog vs. catalog with target candidate removed, forcing grounded abstention (`NONE`) instead of keyword memorization.
- **Dynamic Candidate Shuffling:** Random permutation of catalog order and slot IDs per training step to eliminate list-position bias.
- **Out-of-Fold Calibration:** Temperature scaling + selective prediction policy fitted strictly on entity-disjoint validation splits.

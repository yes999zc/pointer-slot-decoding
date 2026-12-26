# Pointer-Slot Decoding (PSD): Engineering Architecture Specification (v1.3.1)

> **Scope Note (`v1.3.1` Technical Report Edition):** This specification documents the single-KV runtime contract implemented in `src/ptrslot/` (`MNN-Pocket-0.3B` = `302.831M` unique tied parameters; `Qwen3-4B`). For real 4-bit edge bandwidth measurements, clean-room BFCL v4 (official 8-subset data, custom tool-disjoint split) failure modes (including why pre-projection unit-RMSNorm and decoupled head/LoRA gradient clipping are required), and post-audit caveats on legacy `v1.2.x` synthetic benchmarks, see `tech_report_en.pdf` and `README.md`.

## 1. Scope and Problem Formulation

Given a dynamic candidate catalog $C = \{c_0, \dots, c_{K-1}\}$ (where each candidate $c_i$ carries a slot index `#i`, identifier $\text{id}_i$, optional group identifier $g_i$, and textual schema or description) and a user query $q$ (with optional conversation context), Pointer-Slot Decoding (PSD) predicts:

1. A subset of target slots $\mathcal{S} \subseteq \{0, \dots, K-1\}$,
2. A route $r \in \{\texttt{exec}, \texttt{abstain}, \texttt{escalate}\}$ and coarse action class $a$, and
3. When $r = \texttt{exec}$, structured verb or JSON argument payloads bound to each selected slot $i \in \mathcal{S}$.

The architecture executes on a single unmodified causal language model (`taobao-mnn/MNN-Pocket-0.3B` or `Qwen/Qwen3-4B`) and a single shared KV cache, requiring no custom 2D attention masks and no vocabulary expansion.

---

## 2. Single-Backbone Causal Ordering and Labeled Sentinels

PSD reuses reserved control tokens already present in the backbone tokenizer (`<|fim_prefix|>`, `<|fim_middle|>`, `<|box_start|>`, `<|box_end|>`, `<|fim_suffix|>`). Untrusted user queries, context fields, and catalog strings pass through `escape_control_tokens` before tokenization so reserved delimiters cannot be spoofed.

Stage 1 partitions the input sequence into two concatenable segments ($\mathbf{x}_{\text{full}} = \mathbf{x}_{\text{prefix}} \Vert \mathbf{x}_{\text{suffix}}$):

$$\mathbf{x}_{\text{prefix}} = \texttt{STATE} \;\Vert\; \text{Header} \;\Vert\; \big\|_{i=0}^{K-1} \big(\texttt{\#}i \; [\text{group}_i]\; \text{id}_i \;\texttt{|}\; \text{text}_i\big)$$

$$\mathbf{x}_{\text{suffix}} = \text{Context} \;\Vert\; \text{Query} \;\Vert\; \underbrace{\texttt{Q}_{\text{cand}} \Vert \text{OPT}(\texttt{NONE}) \Vert \big\|_{i=0}^{K-1} \text{OPT}_{\text{labeled}}(c_i) \Vert \texttt{DEC}_{\text{cand}}}_{\text{Stage 1A: Candidate Selection}} \;\Vert\; \underbrace{\texttt{Q}_{\text{route}} \Vert \texttt{DEC}_{\text{route}}}_{\text{Stage 1B: Routing}}$$

- **Warm Prefix Reuse:** Because $\mathbf{x}_{\text{prefix}}$ depends only on the catalog $C$, its KV cache can be precomputed once and reused across turns with exact numerical equivalence between cold prefill and warm cache continuation.
- **Labeled Option Sentinels:** Each candidate sentinel embeds the escaped lexical identity without brackets (`src/ptrslot/core/schema.py`),
  $$\text{OPT}_{\text{labeled}}(c_i) = \texttt{<|box\_start|>\#}i \; \text{id}_i \; \text{label}_i\texttt{<|box\_end|>},$$
  anchoring the candidate key state $h_{1+i}$ to its lexical identity while attending back to the full schema in $\mathbf{x}_{\text{prefix}}$ and to the user query in $\mathbf{x}_{\text{suffix}}$.
- **Entity-First Causal Order:** Ordering Stage 1A ahead of Stage 1B allows the routing state $h_{\text{rt}}$ at `DEC_route` to attend to every candidate sentinel activation under standard 1D causal self-attention.

---

## 3. External FP32 Dual Heads and Post-Hoc Temperature Scaling

Let $h_{\text{dec}} \in \mathbb{R}^d$ be the final-layer hidden state at `DEC_cand`, $H_{\text{opts}} = [h_0, \dots, h_K]^\top \in \mathbb{R}^{(K+1) \times d}$ the hidden states at `<|box_end|>` for `NONE` and $c_0, \dots, c_{K-1}$, and $h_{\text{rt}} \in \mathbb{R}^d$ the hidden state at `DEC_route`. Both external heads stay in FP32 (`2.04 MB` at `0.3B`, `5.90 MB` at `4B`).

### 3.1 Multi-Label Unit-RMSNorm Pointer Head

Parameter-free unit RMS normalization $\operatorname{RMS}(x) = x / (\frac{1}{d}\sum_{m=1}^d x_m^2 + \varepsilon)^{1/2}$ ($\varepsilon = 10^{-6}$) stabilizes bilinear matching across quantization grids:

$$z_j = \frac{1}{\sqrt{p}} \big(W_k \operatorname{RMS}(h_j) + b_k\big)^\top \big(W_q \operatorname{RMS}(h_{\text{dec}}) + b_q\big), \qquad j \in \{0, 1, \dots, K\},$$

with projection dimension $p = 256$ and uncalibrated Bernoulli probabilities $p_j^{\text{raw}} = \sigma(z_j)$.

### 3.2 Multi-Slot Boundary-Margin Cascade Gate (`CascadeGateMLP`)

Before post-hoc temperature scaling, `CascadeGateMLP` consumes $\operatorname{RMS}(h_{\text{rt}})$, the uncalibrated pointer probabilities $p_0^{\text{raw}}, p_{1:K}^{\text{raw}}$, and unit-RMS-normalized candidate states $\tilde{h}_j = \operatorname{RMS}(h_j)$:

$$\phi = \Big[\operatorname{RMS}(h_{\text{rt}}) \;;\; p_0^{\text{raw}} \;;\; \max_{j \ge 1} p_j^{\text{raw}} \;;\; \Delta_{\text{bnd}} \;;\; \frac{1}{4}\sum_{j=1}^{K} \mathbb{I}[p_j^{\text{raw}} \ge \tau] \;;\; \frac{\sum_{j=1}^{K} p_j^{\text{raw}} \tilde{h}_j}{\max\!\big(1,\, \sum_{j=1}^{K} p_j^{\text{raw}}\big)}\Big],$$

producing raw route and action logits $(\mathbf{u}_{\text{rt}}, \mathbf{u}_{\text{act}})$. With $\mathcal{H} = \{i \ge 1 : p_i^{\text{raw}} \ge \tau\}$ and $\mathcal{M} = \{1, \dots, K\} \setminus \mathcal{H}$ ($\tau = 0.5$), the multi-slot boundary margin is:

$$\Delta_{\text{bnd}} = \begin{cases}
\min_{i \in \mathcal{H}} p_i^{\text{raw}} - \max_{j \in \mathcal{M}} p_j^{\text{raw}} & \text{if } \mathcal{H} \neq \emptyset \text{ and } \mathcal{M} \neq \emptyset, \\
\min_{i \in \mathcal{H}} p_i^{\text{raw}} & \text{if } \mathcal{M} = \emptyset, \\
p_{(1)}^{\text{raw}} - p_{(2)}^{\text{raw}} & \text{if } \mathcal{H} = \emptyset.
\end{cases}$$

### 3.3 Validation Temperatures, Slot Policy, and Joint Confidence

At inference, out-of-fold validation temperatures $(T_{\text{ptr}}, T_{\text{rt}}, T_{\text{act}})$ calibrate the logits:

$$p_j = \sigma(z_j / T_{\text{ptr}}), \qquad p_{\text{rt}} = \operatorname{softmax}(\mathbf{u}_{\text{rt}} / T_{\text{rt}}), \qquad \hat{r} = \arg\max p_{\text{rt}}, \qquad \hat{a} = \arg\max \operatorname{softmax}(\mathbf{u}_{\text{act}} / T_{\text{act}}).$$

Active slots $\mathcal{S}$ are selected from $p_{1:K}$ via the validation-fitted `PointerSelectionPolicy` (action-specific threshold offsets, slot-count threshold adjustments, group-aware probability-gap pruning, per-action `max_slots`, and `fill_floor` fallback). Stage-1 confidence is defined as:

$$c_{\text{S1}} = \begin{cases}
p_{\text{rt}}(\texttt{exec}) \prod_{i \in \mathcal{S}} p_{1+i} & \text{if } \hat{r} = \texttt{exec} \text{ and } \mathcal{S} \neq \emptyset, \\
0 & \text{if } \hat{r} = \texttt{exec} \text{ and } \mathcal{S} = \emptyset, \\
p_{\text{rt}}(\texttt{abstain}) \cdot p_0 & \text{if } \hat{r} = \texttt{abstain}, \\
p_{\text{rt}}(\texttt{escalate}) \cdot \max\!\big(p_0,\, 1 - \max_{j \ge 1} p_j\big) & \text{if } \hat{r} = \texttt{escalate}.
\end{cases}$$

For `exec` predictions with constrained Stage-2 token log-probabilities $\{\ell_t\}_{t=1}^{L}$, PSD also computes training-free Stage-2 joint confidence:
- Length-normalized geometric mean (`geom_mean`): $c_{\text{joint}} = c_{\text{S1}} \cdot \exp(\frac{1}{L}\sum_{t=1}^{L} \ell_t)$
- Exact sequence likelihood (`seq_prod`): $c_{\text{joint}} = c_{\text{S1}} \cdot \exp(\sum_{t=1}^{L} \ell_t)$

---

## 4. Single-KV Stage-2 Constrained Decoding

If $\hat{r} \in \{\texttt{abstain}, \texttt{escalate}\}$ or $\mathcal{S} = \emptyset$, inference terminates immediately with zero decoded Stage-2 tokens. Otherwise, for each selected slot $i \in \mathcal{S}$, the executor appends the immutable slot prefix (`#07=`) directly onto the Stage-1 KV cache $\mathcal{K}_{\text{S1}}$ without re-prefilling and greedily decodes only the short argument span (`{...}` or repeated-call array `[{...},{...}]`) under BPE-safe finite-Trie or balanced-JSON grammars (`FiniteTrieGrammar`, `BalancedJsonGrammar`, `BalancedJsonValueGrammar`).

---

## 5. Three-Stage Training and Self-OPD W4A16 QAT

1. **Stage 3A (Stage-1 Warmup):** Trains a single LoRA adapter ($r = 32, \alpha = 64$ across attention and MLP projections) jointly with the FP32 dual heads using Bernoulli BCE, route/action cross-entropy, and multi-positive candidate contrastive loss.
2. **Stage 3B (Pointer-KL Anchored Joint Fine-Tuning):** Adds loss-masked Stage-2 argument cross-entropy ($\lambda_{\text{ar}}$) while anchoring Stage-1 pointer logits to the frozen Stage-3A teacher via forward Bernoulli KL ($\lambda_{\text{kl}} = 0.50$), then merges LoRA into a single BF16 backbone.
3. **Stage 3C (Full-Parameter W4A16 STE Self-OPD QAT):** Unfreezes 100% of backbone weights wrapped in zero-point-aligned affine group-64 4-bit Straight-Through Estimator (STE) modules alongside the unfrozen FP32 Stage-1 heads, optimizing Top-$K$ ($K = 64$) reverse-KL on-policy distillation over Stage-2 tokens plus ground-truth cross-entropy and Stage-1 KL preservation. On 40 GB GPUs at 4B scale, `bf16_sr_full` combines cached-teacher Self-OPD, chunked `BF16StochasticAdamW` with unbiased stochastic rounding, and Stage-3C gradient checkpointing.

Across all stages, 25% of positive training examples are paired with length-preserving counterfactual candidate-deletion examples (target removed and replaced with a same-split distractor so catalog size $K$ is unchanged), and candidate ordering is permuted dynamically per epoch.

# Edge Deployment Formats Feasibility Report (`0.3B MCP + PSD`)

**Model:** `MNN-Pocket-0.3B` fine-tuned with Pointer-Slot Decoding (`bfcl_mcp`, `K=32`)  
**Base Architecture (`config.json`):** `Qwen3ForCausalLM` (`model_type="qwen3"`, `28` layers, `hidden_size=896`, `14` Q heads / `2` KV heads, `head_dim=64`, `intermediate_size=2560`, `vocab_size=65536`, `tie_word_embeddings=true`)  
**External Heads Contract:** `dual_heads.safetensors` (`float32`, unquantized, `509,984` params, `2,041,224` bytes / `2.04 MB`) + `heads_meta.json` (validation-fitted calibration temperatures and `PointerSelectionPolicy`).

---

## 1. Executive Verdict

| Target Format / Runtime | Status | Quantization Grid Match | Single-KV + External Heads Contract | Packaging Readiness |
| :--- | :---: | :---: | :--- | :--- |
| **Apple MLX (`4-bit affine, g=64`)** | **SHIPPED & VERIFIED** | **Exact (`< 1e-8`)** vs. PSD Stage-3C affine group-64 | Native `model.model(x, cache)` hidden taps + `embed_tokens.as_linear` Stage-2 continuation; **zero PyTorch** | Built, SHA-256 verified, and benchmarked end-to-end on `N=600` (`K=32`) |
| **GGUF / `llama.cpp` (`Q4_K_M` / `Q4_0`)** | **Feasible with Custom `libllama` Harness (Not Bundled)** | Approximate (k-quant / symmetric block-32, not affine group-64) | Standard `llama-cli` / Ollama / LM Studio **cannot** mount `dual_heads.safetensors`; requires custom `libllama` C/C++ harness | `llama-quantize` & `libllama 1.2.0` (build `13368`) support `qwen3`, but `convert_hf_to_gguf.py` & Python `gguf` are not included in the reference environment |
| **Alibaba MNN (`MNN-LLM` 4-bit block-64)** | **Feasible with C++ `MNN::Transformer::Llm` Harness (Not Bundled)** | Close match (`--quant_bit 4 --quant_block 64 --asymmetric`) | Requires custom C++ `MNN::Transformer::Llm` wrapper reading pre-`lm_head` hidden states + FP32 `dual_heads` | `MNNConvert`, `MNN` Python package, and `llmexport.py` are not included in the reference environment (requires CMake source build) |

---

## 2. Why Standard Single-File LLM Runners Cannot Execute PSD Directly

Although PSD uses a **100% unmodified causal `Qwen3ForCausalLM` backbone** (zero custom 2D attention masks, zero vocabulary expansion), its runtime contract requires three tightly coupled operations on a single shared KV cache:

1. **Stage-1 Causal Prefill + Multi-Position Hidden-State Tap:** Run one causal prefill over `prefix_ids + suffix_ids` and extract post-final-RMSNorm hidden vectors `h[t] ∈ R^896` at `K + 3` specific sentinel positions (`opt_end_positions[0..K]`, `decide_cand_pos`, `decide_route_pos`), **while retaining the populated KV cache**.
2. **External FP32 Dual Heads (`dual_heads.safetensors`, `2.04 MB`):** Evaluate the unit-RMSNorm bilinear pointer head (`MultiLabelPointerHead`) and boundary-margin `CascadeGateMLP` in FP32, apply validation-fitted temperatures (`t_ptr`, `t_route`, `t_action`) and `PointerSelectionPolicy`. On `abstain` or `escalate`, **terminate immediately with `0` decoded tokens**.
3. **Zero-Re-Prefill Stage-2 Constrained Continuation:** On `exec`, inject immutable slot prefixes (`\n<s2>mcp:#06={`) directly onto the **exact Stage-1 KV cache** and run balanced-JSON grammar-constrained greedy decoding for only the short argument payload.

Generic OpenAI-compatible or CLI runners (Ollama, LM Studio, `llama-cli`, `llama-server`, vanilla vLLM) expose text-only completion APIs and do not expose mid-sequence hidden-state extraction coupled to live KV-cache continuation.

---

## 3. GGUF / `llama.cpp` Feasibility Analysis

### 3.1 Reference Toolchain Inspection
- Installed via Homebrew: `llama.cpp` `v1.2.0` (build `13368`, commit `7b923e60a`, arm64 Metal), including `llama-quantize`, `llama-cli`, `llama-bench`, and `libllama.1.2.0.dylib`.
- **Architecture check:** `libllama 1.2.0` natively supports `Qwen3ForCausalLM` (`qwen3` GGUF architecture).
- **C API contract check (`llama.h`):** `libllama` exposes:
  - `LLAMA_POOLING_TYPE_NONE = 0`
  - `llama_set_embeddings(ctx, true)` + `llama_get_embeddings_ith(ctx, i)` to extract post-final-RMSNorm hidden states at every marked token (`batch.logits[pos] = true`) during Stage-1 prefill.
  - `llama_set_embeddings(ctx, false)` + `llama_get_logits_ith(ctx, i)` to continue Stage-2 constrained decoding on the **same `llama_context` KV cache** without re-prefill.

### 3.2 Current Packaging Requirements
1. **Missing Python Converter:** Homebrew's `llama.cpp` bottle ships only compiled C++ binaries and headers; neither `convert_hf_to_gguf.py` nor the `gguf` Python library is included in the reference environment.
2. **Quantization-Grid Divergence:** `llama-quantize` formats (`Q4_K_M`, `Q4_0`) use super-block k-quants or symmetric block-32 quantization rather than PSD's zero-point-aligned affine group-64 grid. Shipping a GGUF artifact without re-evaluating `N=600` accuracy parity and re-checking calibration (`t_ptr`, `t_route`, `t_action`) would violate verification discipline.
3. **Runtime Harness Needed:** No C++ `libllama` PSD runner exists in this repo yet to mount `dual_heads.safetensors` alongside the `.gguf` backbone.

### 3.3 Reproducible GGUF Backbone Export Commands (When `llama.cpp` Source Is Present)
```bash
# 1. Clone a pinned llama.cpp release matching libllama (e.g., build 13368)
git clone --depth 1 https://github.com/ggml-org/llama.cpp.git /tmp/llama.cpp
pip install -r /tmp/llama.cpp/requirements/requirements-convert_hf_to_gguf.txt

# 2. Convert fused BF16 Qwen3 backbone -> F16 GGUF (external dual_heads.safetensors stays FP32)
python3 /tmp/llama.cpp/convert_hf_to_gguf.py \
  ./mnn-pocket-0.3b-mcp-psd/qat_fused_model \
  --outfile ./mnn-pocket-0.3b-mcp-psd-f16.gguf \
  --outtype f16

# 3. Quantize backbone to Q4_K_M (keeping external dual_heads.safetensors exact FP32)
llama-quantize \
  ./mnn-pocket-0.3b-mcp-psd-f16.gguf \
  ./mnn-pocket-0.3b-mcp-psd-q4_k_m.gguf \
  Q4_K_M
```

---

## 4. Alibaba MNN (`MNN-LLM`) Feasibility Analysis

### 4.1 Architecture & Quantization Fit
- The base model (`taobao-mnn/MNN-Pocket-0.3B`) originates from Alibaba MNN's Qwen3 mobile line.
- MNN's `llmexport.py --quant_bit 4 --quant_block 64 --asymmetric` closely aligns with PSD's group-64 affine W4A16 quantization scheme.
- In C++ MNN-LLM (`MNN::Transformer::Llm`), a thin wrapper can invoke the pre-`lm_head` hidden-state forward pass during Stage 1, evaluate `dual_heads.safetensors` (`2.04 MB` FP32) in C++/ARM NEON, and continue Stage-2 constrained decoding on the retained KV cache.

### 4.2 Current Packaging Requirements
1. **Source Build Required:** Neither `MNNConvert`, the `MNN` Python wheel, nor `transformers/llm/export/llmexport.py` from the Alibaba MNN repository is bundled by default (not available via Homebrew; requires compiling MNN from source with `-DMNN_BUILD_CONVERTER=ON -DMNN_BUILD_LLM=ON`).
2. **External Head Integration:** Exporting `llm.mnn` alone without compiling and end-to-end testing the C++ `dual_heads` + Stage-2 grammar runner would leave an unverified artifact.

### 4.3 Reproducible MNN Backbone Export Commands (Linux/macOS with MNN Built)
```bash
# 1. Clone and build Alibaba MNN with LLM + Converter enabled
git clone --depth 1 https://github.com/alibaba/MNN.git /tmp/MNN
cmake -S /tmp/MNN -B /tmp/MNN/build \
  -DMNN_BUILD_CONVERTER=ON -DMNN_BUILD_LLM=ON -DMNN_LOW_MEMORY=ON -DMNN_ARM82=ON
cmake --build /tmp/MNN/build -j

# 2. Export Qwen3 backbone to 4-bit asymmetric block-64 MNN (external dual_heads.safetensors stays FP32)
python3 /tmp/MNN/transformers/llm/export/llmexport.py \
  --path ./mnn-pocket-0.3b-mcp-psd/qat_fused_model \
  --export mnn \
  --quant_bit 4 \
  --quant_block 64 \
  --asymmetric \
  --dst_path ./mnn-pocket-0.3b-mcp-psd-mnn-4bit
```

---

## 5. Recommendation

Ship **Apple MLX packed 4-bit (`bits=4, group_size=64, mode="affine"`)** as the primary turnkey edge release (`pointer-slot-decoding-0.3b-mcp-mlx-4bit`) because it:
1. Matches PSD's Stage-3C W4A16 affine quantization grid to `< 1e-8`,
2. Runs end-to-end on Apple Silicon Metal GPU with **zero PyTorch dependency**, and
3. Is verified end-to-end on the full `N=600` (`K=32`) server-name-disjoint MCP benchmark.

Defer GGUF and MNN artifact uploads until dedicated C++ `libllama` / `MNN::Transformer::Llm` dual-head harnesses are implemented and end-to-end parity-tested on `N=600`.

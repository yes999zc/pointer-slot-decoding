<div align="center">

# Pointer-Slot Decoding (PSD)

### *面向量化与多工具智能体的单骨干、单 KV 缓存统一结构化执行架构*

**[English](README.md) · [简体中文](README_zh.md)**

<p>
  <a href="https://psd.bakeyzhang.dev"><img src="https://img.shields.io/badge/Project_Page-psd.bakeyzhang.dev-0F766E.svg?logo=githubpages&logoColor=white" alt="项目主页"></a>
  <a href="https://doi.org/10.5281/zenodo.25436807"><img src="https://zenodo.org/badge/github/1503899180.svg" alt="Zenodo DOI"></a>
  <a href="https://github.com/yes999zc/pointer-slot-decoding/releases/download/v1.1.1/Pointer-Slot-Decoding_arXiv_v1.1.1_PubFigs.pdf"><img src="https://img.shields.io/badge/Paper_PDF-v1.1.1-0072B2.svg?logo=adobeacrobatreader&logoColor=white" alt="论文 PDF v1.1.1"></a>
  <a href="#arxiv-status"><img src="https://img.shields.io/badge/arXiv-In_Progress-B31B1B.svg?logo=arxiv&logoColor=white" alt="arXiv 进行中"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-2563EB.svg" alt="Apache-2.0 协议"></a>
</p>

<p>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB.svg?logo=python&logoColor=white" alt="Python 3.11+"></a>
  <a href="#main-results"><img src="https://img.shields.io/badge/Verified_Scales-0.3B_%26_4B-4F46E5.svg" alt="实证规模 0.3B & 4B"></a>
  <a href="#quickstart"><img src="https://img.shields.io/badge/Pytest-106_Passed-16A34A.svg?logo=pytest&logoColor=white" alt="Pytest 106 项通过"></a>
  <a href="https://huggingface.co/Bask2021/pointer-slot-decoding-0.3b-mcp"><img src="https://img.shields.io/badge/Hugging_Face-0.3B_MCP_Live-16A34A.svg?logo=huggingface&logoColor=white" alt="Hugging Face 0.3B MCP 已上线"></a>
  <a href="https://www.modelscope.ai/models/CONG_ZHANG/pointer-slot-decoding-0.3b-mcp"><img src="https://img.shields.io/badge/ModelScope-0.3B_MCP_Live-0F766E.svg" alt="ModelScope 0.3B MCP 已上线"></a>
</p>

**[项目展示页](https://psd.bakeyzhang.dev) · [论文 PDF（`v1.1.1`）](https://github.com/yes999zc/pointer-slot-decoding/releases/download/v1.1.1/Pointer-Slot-Decoding_arXiv_v1.1.1_PubFigs.pdf) · [HF 权重](https://huggingface.co/Bask2021/pointer-slot-decoding-0.3b-mcp) · [ModelScope](https://www.modelscope.ai/models/CONG_ZHANG/pointer-slot-decoding-0.3b-mcp) · [核心亮点](#why-psd) · [方法架构](#architecture) · [主要结果](#main-results) · [科学边界](#honest-scientific-boundaries) · [快速上手](#quickstart) · [引用信息](#citation)**

<br/>

<img src="docs/assets/psd_how_it_works_zh.png" alt="Pointer-Slot Decoding (PSD) 怎么工作？—— 4 大模块 + 1 份缓存" width="96%"/>

<p><em><strong>一句话看懂：</strong>1 个基础 LLM 只读一遍指令和工具清单，把记忆存进 1 份共用 KV Cache；超轻 2–6 MB FP32 指针与意图外挂头要么 <strong>0 字输出立刻早退</strong>（快 3×），要么原地锁死工具编号、让同一个 LLM 直接复用刚才的记忆填入短 JSON 参数——全程 <strong>0% 编造工具名</strong>。</em></p>

</div>

---

<a id="news"></a>
## 动态与路线图

- **`2026-12-20` · 开源权重正式上线（`0.3B MCP + PSD`，Apache-2.0）与 `v1.1.1` 发布：** 验证版 `MNN-Pocket-0.3B` 权重（`BF16` + `W4A16` + `2.04 MB` FP32 双外部头）现已同步上线 **[Hugging Face](https://huggingface.co/Bask2021/pointer-slot-decoding-0.3b-mcp)** 与 **[ModelScope](https://www.modelscope.ai/models/CONG_ZHANG/pointer-slot-decoding-0.3b-mcp)**（L4 实测复现 `74.67%` BF16 / `70.00%` W4A16 E2E、`0.00%` 幻觉、`100.00%` 拒答；Apple Silicon MPS 实机 `demo.py` 0-token 拒答早退 `105–126 ms`），并同步发布更新版 [论文 PDF（`v1.1.1`）](https://github.com/yes999zc/pointer-slot-decoding/releases/download/v1.1.1/Pointer-Slot-Decoding_arXiv_v1.1.1_PubFigs.pdf)、概念 DOI [`10.5281/zenodo.25436807`](https://doi.org/10.5281/zenodo.25436807) 与 [中文精读版全文](paper/zh/Pointer-Slot-Decoding_中文精读版_v1.1.md)。
- **`2026-12-20` · 双语学术项目主页上线：** 交互式实验对比表、7 图灯箱与一键中英切换，访问 **[psd.bakeyzhang.dev](https://psd.bakeyzhang.dev)**。
- **`进行中` · arXiv 预印本投稿（`cs.CL` / `cs.LG`）：** 干净的 `pdflatex` 投稿源码包已就绪，诚挚欢迎合格学者背书（[详情](#arxiv-status)）。

---

<a id="why-psd"></a>
## 为什么需要 PSD？核心亮点速览

当前 LLM 智能体的结构化执行长期割裂为两条路线：**仅预填充决策模型**（极快、0 输出 token，但无法输出自由 JSON 参数或重复多工具链）与**自回归语法受限解码**（`AR+GBNF` / Trie — 语法合法，但在小模型上面临严重的近邻前缀混淆、目录排列翻转与 4-bit 量化脆弱性）。**PSD 在单个标准因果骨干与同一份共享 KV 缓存中将二者合二为一：**

| 评估维度 | PSD 核心表现 | 实证范围 |
| :--- | :--- | :--- |
| **大型近邻工具目录（`K = 32–36`）** | `0.3B` MCP QAT 领先 **`+10.50 pp`**（`75.50%` vs. `65.00%`）· `4B` MCP QAT 达 **`97.17%`**（较无保底 AR QAT `+6.17 pp`；较最优未退化 AR PTQ `96.83%` 持平略优且翻转降至 `2.17%` vs. `3.61%`）· `4B` GUI QAT 非升级 **`100.00%`**（`540/540`）、翻转率 **`0.00%`** | `MNN-Pocket-0.3B` 与 `Qwen3-4B`，`A100-40GB` |
| **热执行提速与 0-Token 早退** | 热 GUI 执行提速 **`2.36×–2.58×`**（`4B` 阶段 2 平均仅 `2.97` vs. `11.88` tokens）· 跨全任务热拒答早退提速 **`3.05×–3.42×`**（**0 个解码 token**） | 同步三切片延迟（`torch.cuda.synchronize`） |
| **真实打包 4-Bit 端侧运行** | 磁盘仅 **`169.14 MB`** · 峰值 RSS `395.69 MB` · 热 p50 **`51.55 ms`** · 修复后 E2E **`98.33%`**（实体 `100.00%`、翻转 `0.00%`）· C++ MNN **`99.2%`**（异构 `25/25`） | 真实打包 4-bit Apple MLX 与 C++ MNN CPU |
| **零幻觉与极低开销** | 全行 **`0.00%`** 越界实体幻觉 · 零自定义 2D 掩码 · 零词表扩展 · FP32 外部头极轻（`0.3B` 仅 **`2.04 MB`**；`4B` 仅 **`5.90 MB`** / `0.0367%`） | 全部 4 大领域（`0.3B` 与 `4B`） |

<details>
<summary><strong>实证诊断：为什么无约束 4-Bit AR 与动态 Trie 掩码在小模型上会失效？（展开看图）</strong></summary>

<br/>

<p align="center">
  <img src="docs/assets/fig_diagnosis.png" alt="实证诊断：量化不对称性与动态 Trie 近邻前缀坍塌" width="92%"/>
</p>

在基准 #1（`eval_120`，真实 4-bit Apple MLX）上，4-bit PTQ 使无约束 `0.3B` AR 实体幻觉激增 3 倍（`3.33% → 10.00%`）、三随机种子翻转率飙升至 `45.0%`，而双线性指针头稳守 `96.7%`（`0.0%` 幻觉）。引入 Trie 掩码虽能清零幻觉，却将 `Qwen3-0.6B` 残余设备错误的 `84.6%`（`11/13`）挤压为同域近邻兄弟混淆。

</details>

---

<a id="architecture"></a>
## 方法架构

<p align="center">
  <img src="docs/assets/fig1_architecture.png" alt="指针-槽位解码（PSD）单骨干、单 KV 缓存统一架构" width="96%"/>
</p>

PSD 直接运行在标准因果解码器（`MNN-Pocket-0.3B`、`Qwen3-4B`）之上，**零自定义 2D 注意力掩码**、**零词表扩展**（复用词表既有保留控制 token，并对不可信输入执行确定性转义防注入）：

| 阶段 | 核心机制 | 运行时保障 |
| :--- | :--- | :--- |
| **阶段 1A · 可缓存目录前缀 + 带标签哨兵** | 比特级复用目录前缀 KV（`STATE + #0..#(K-1)`），追加转义查询与带标签选项哨兵（`<\|box_start\|>#i id [label]<\|box_end\|>`），经轻量 FP32 单位 RMSNorm 指针头独立打分 `NONE` + `K` 个候选。 | 恒定热前缀复用；FP32 外部头仅 `2.04 MB`（`0.3B`）/ `5.90 MB`（`4B`） |
| **阶段 1B · 多槽位边界间隔门（`Δ_bnd`）** | 严格遵循 `entity_first` 因果顺序，紧凑 FP32 级联 MLP 汇总 `RMS(h_rt)`、指针概率统计、激活槽位数及 `Δ_bnd = min(H) - max(M)`，决策 `exec` / `abstain` / `escalate`。 | `abstain` / `escalate` 时 **0 个解码 token** 直接早退（快 `3.05×–3.42×`） |
| **阶段 2 · 单 KV 钉住槽位受限解码** | 零重算直接复用阶段 1 KV 缓存，由执行器确定性钉住选中槽位 ID（单次 `#05={...}`、并行多工具或重复数组 `#05=[{...},{...}]`），仅解码极短的语法受限 JSON 参数。 | **0.00%** 越界工具名幻觉；GUI 阶段 2 token 减少约 4 倍 |

训练协议结合 `25%` 等长候选删减反事实样本、动态目录打乱、阶段 3B 指针-KL 锚定联合微调，以及阶段 3C 未冻结 FP32 阶段 1 头部的 W4A16 STE 反向 KL Self-OPD QAT。完整数学推导详见 [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md)。

---

<a id="main-results"></a>
## 主要结果

下文全部数值与 [`paper/tables/*.tex`](paper/tables/) 及 [`paper/tables/generated_macros.tex`](paper/tables/generated_macros.tex) 保持 **100% 字节级一致**（`v1.0_Clean_03B_4B` 干净评测范围：零 `8B` 行、零提示泄露，全部受限与 PSD 行均为 `0.00%` 幻觉）。

### 核心指标总览（W4A16 QAT 与真实 4-Bit 端侧）

| 基准与模型规模 | 硬件 / 量化模式 | `PSD` 总体（非升级） | `AR+GBNF` 总体（非升级） | `PSD` vs. `AR` 差值 | 3-Seed 翻转（`PSD` / `AR`） | 热延迟提速（执行 / 拒答） |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **MCP（`K=32`）· 0.3B** | A100 · W4A16 QAT† | **75.50%**（`81.48%`） | 65.00%（`72.22%`） | **`+10.50 pp`** | **11.22%** / 15.06% | `0.97×` / **`3.05×`** |
| **MCP（`K=32`）· 4B** | A100 · W4A16 QAT† | **97.17%**（`96.85%`） | 91.00%§（`90.00%`） | **`+6.17 pp`**§ | **2.17%** / 7.78% | `1.13×` / **`3.22×`** |
| **GUI（`K=36`）· 0.3B** | A100 · W4A16 QAT† | **88.00%**（`97.78%`） | 81.00%（`90.00%`） | **`+7.00 pp`** | **1.61%** / 2.50% | **`2.58×`** / **`3.25×`** |
| **GUI（`K=36`）· 4B** | A100 · W4A16 QAT† | 95.17%（**`100.00%`**） | **98.50%**‡（`98.33%`） | 非升级 **`+1.67 pp`** | **0.00%** / 1.00% | **`2.36×`** / **`3.20×`** |
| **智能家居 `eval_120` · 0.3B** | **真实 4-bit MLX** | **98.33%** 修复后（`95.00%` 原始） | — | 实体 **`100.00%`** | **0.00%** 翻转 | **`51.55 ms`**（磁盘 `169.14 MB`） |
| **智能家居 `eval_500` · 0.3B** | **真实 4-bit C++ MNN** | **99.2%**（异构 `25/25`） | — | 幻觉 **`0.00%`** | **0.0%** 同房间误报 | `278.89 ms` @ `N=60` CPU |

> **† 量化来源披露：** CUDA W4A16 行均采用 `simulated_bf16_fake_quant`（group-64 仿射伪量化，`is_real_int4_kernel=False`）与纯 Python 参考语法掩码；真实打包 4-bit 硬件内核（`is_real_int4_kernel=True`）由 Apple MLX 与 C++ MNN 端侧实测独立验证。  
> **§ 4B MCP 无保底 QAT 协议透明披露：** `0.3B` 采用了 Plan-A 验证集保底（`ptq_valid_floor`，commit `2dacf7b`），而 `4B` 跑在同条件无保底协议（`eff6142`）下，`AR+GBNF QAT` 从 PTQ `96.83%` 过拟合退化至 `91.00%`，`PSD QAT` 则单调升至 `97.17%`。即使对比未退化的最优 `AR+GBNF PTQ`（`96.83%`，即加保底后 4B AR QAT 可守住的水平），`PSD QAT` 仍持平略优（`+0.34 pp`），同时将 3-Seed 翻转率压降至 **`2.17%`**（vs. `3.61%`）并实现 **`3.22×`** 热拒答早退。  
> **‡ 非升级切片（`N=540`）：** 在 `4B` GUI 上，`AR+GBNF QAT` 依靠对 2 组固定合成 `escalate` 模板（`N=60`）的 `100.00%` 记忆领跑总体（`98.50%`），而 `PSD QAT` 在真实执行与拒答查询上取得 **`100.00%`（`540/540`）**、**`0.00%`** 翻转率与 **`0.0065`** OOF ECE。

<p align="center">
  <img src="docs/assets/fig2_cross_domain_03b_4b.png" alt="0.3B 至 4B 跨领域精度-延迟帕累托前沿" width="95%"/>
</p>
<p align="center"><em><strong>图 2 — 跨领域精度-延迟帕累托前沿（0.3B → 4B，A100-40GB）：</strong> 无论是未见 MCP 服务器（<code>K=32</code>）还是未见 GUI 应用（<code>K=36</code>），PSD 均稳定推向左上方最优区域（更高非升级准确率、更低热执行延迟）。</em></p>

<details>
<summary><strong>展开完整 28 行 A100-40GB 跨领域主表（BF16 / W4A16 PTQ / W4A16 QAT / Pointer-Only）</strong></summary>

<br/>

公平全参数 W4A16 QAT 预算对齐（`MNN-Pocket-0.3B` Plan-A `r2_fixed`；`Qwen3-4B` `bf16_sr_full`）与 `torch.cuda.synchronize()` 同步三切片延迟：

| 基准与模型规模 | 范式与精度 | 总体 E2E (600) | 非升级 Non-Esc (540) | 3-Seed 翻转率 | OOF ECE | 热执行 p50 (ms) | 热拒答 p50 (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **MCP（`K=32`）· 0.3B** | `AR+GBNF (BF16)` | 71.67% | 78.89% | 17.72% | 0.1981 | 1265.6 | 211.8 |
| | `AR+GBNF (W4A16 PTQ†)` | 65.00% | 72.22% | 15.06% | 0.2637 | 1262.7 | 207.6 |
| | `AR+GBNF (W4A16 QAT†)` | 65.00% | 72.22% | 15.06% | 0.2637 | 1267.5 | 207.5 |
| | `Pointer-Only (BF16)` | 24.83% | 27.59% | 7.17% | 0.6718 | 69.3 | 69.0 |
| | `PSD (BF16)` | **78.67%** | **87.41%** | 8.89% | 0.1338 | 981.0 | 63.7 |
| | `PSD (W4A16 PTQ†)` | 72.67% | 80.74% | 9.39% | 0.1743 | 1200.5 | 64.9 |
| | `PSD (W4A16 QAT†)` | **75.50%** | 81.48% | 11.22% | 0.1655 | 1312.5 | **68.0** (`3.05×`) |
| **MCP（`K=32`）· 4B** | `AR+GBNF (BF16)` | **97.67%** | 97.41% | 3.06% | 0.0138 | 1469.7 | 238.5 |
| | `AR+GBNF (W4A16 PTQ†)` | 96.83% | 96.48% | 3.61% | 0.0204 | 1452.8 | 236.8 |
| | `AR+GBNF (W4A16 QAT†)` | 91.00% | 90.00% | 7.78% | 0.0124 | 1454.7 | 239.3 |
| | `Pointer-Only (BF16)` | 32.00% | 27.78% | 3.67% | 0.6624 | 72.7 | 73.8 |
| | `PSD (BF16)` | 95.83% | **98.70%** | 3.17% | 0.0251 | 1257.0 | 72.7 |
| | `PSD (W4A16 PTQ†)` | 96.17% | 98.33% | 3.78% | 0.0283 | 1273.2 | 74.5 |
| | `PSD (W4A16 QAT†)` | **97.17%** | 96.85% | **2.17%** | 0.0283 | 1291.4 | **74.3** (`3.22×`) |
| **GUI（`K=36`）· 0.3B** | `AR+GBNF (BF16)` | 80.50% | 89.44% | 2.06% | 0.1743 | 604.6 | 206.1 |
| | `AR+GBNF (W4A16 PTQ†)` | 81.00% | 90.00% | 2.17% | 0.1503 | 627.1 | 207.9 |
| | `AR+GBNF (W4A16 QAT†)` | 81.00% | 90.00% | 2.50% | 0.1689 | 611.0 | 209.0 |
| | `Pointer-Only (BF16)` | 48.50% | 53.89% | 0.89% | 0.3905 | 63.2 | 62.8 |
| | `PSD (BF16)` | **88.67%** | **98.52%** | 1.00% | 0.0588 | 228.7 | 63.2 |
| | `PSD (W4A16 PTQ†)` | 87.50% | 97.22% | 1.89% | 0.0687 | 236.8 | 64.9 |
| | `PSD (W4A16 QAT†)` | **88.00%** | 97.78% | 1.61% | 0.0775 | **237.1** (`2.58×`) | **64.4** (`3.25×`) |
| **GUI（`K=36`）· 4B** | `AR+GBNF (BF16)` | 94.33% | 99.44% | 2.06% | 0.0495 | 617.6 | 230.6 |
| | `AR+GBNF (W4A16 PTQ†)` | 90.00% | 99.07% | 2.89% | 0.0909 | 611.7 | 225.2 |
| | `AR+GBNF (W4A16 QAT†)` | **98.50%** | 98.33% | 1.00% | 0.0219 | 614.3 | 228.7 |
| | `Pointer-Only (BF16)` | 53.17% | 55.00% | 1.56% | 0.4275 | 71.7 | 72.7 |
| | `PSD (BF16)` | 93.50% | 99.81% | 1.17% | 0.0242 | 258.0 | 71.4 |
| | `PSD (W4A16 PTQ†)` | 91.67% | 98.52% | 1.11% | 0.0394 | 256.6 | 72.8 |
| | `PSD (W4A16 QAT†)` | 95.17% | **100.00%** | **0.00%** | **0.0065** | **259.9** (`2.36×`) | **71.6** (`3.20×`) |

</details>

<details>
<summary><strong>展开同步三切片热延迟拆解（图 3）</strong></summary>

<br/>

<p align="center">
  <img src="docs/assets/fig3_latency_3slice.png" alt="A100-40GB 同步三切片热延迟对比" width="95%"/>
</p>

严格隔离 `exec_matched_catalog` 与 `abstain_early_exit` 后，PSD 在 GUI 上展现 **`2.36×–2.58×`** 热执行提速（阶段 2 token 减少约 4 倍：`4B` `2.97` vs. `11.88`；`0.3B` `3.19` vs. `12.66`），并在全任务全尺度上实现稳定的 **`3.05×–3.42×`** 零 token 拒答早退。

</details>

<details>
<summary><strong>展开真实打包 4-Bit Apple MLX 端侧完整表（Round 3 <code>eval_120</code> 与 <code>v3.8_clean</code>）</strong></summary>

<br/>

基于 `MNN-Pocket-0.3B`（`2.04 MB` FP32 外部头，真实打包 4-bit `real_int4_mlx`，`is_real_int4_kernel=True`）的只读匿名化端侧汇总指标：

| 评测快照 | 运行时变体（真实 MLX） | 原始 E2E | 修复后 E2E | 实体 / M1 | 幻觉率 | 3-Seed 翻转率 | OOF ECE | 磁盘占用 | 峰值 RSS | 热 p50 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Round 3 `eval_120`** *（10 工具）* | `PSD BF16` | 91.67% | 95.00% | 96.67% | 0.00% | 4.17% | 0.0379 | 584.13 MB | 824.92 MB | 61.93 ms |
| | `PSD 4-bit PTQ` | 90.83% | 94.17% | 95.83% | 0.00% | 6.67% | 0.0480 | 169.14 MB | 397.84 MB | 52.62 ms |
| | `PSD 4-bit Self-OPD QAT` | **95.00%** | **98.33%** | **100.00%** | 0.00% | **0.00%** | **0.0183** | 169.14 MB | 395.69 MB | **51.55 ms** |
| **阶段快照 `v3.8_clean` `eval_500`*** *（17 工具）* | `PSD BF16` | — | 97.8% | 98.75% | 0.00% | 0.0% | 0.0114 | 584.14 MB | 851.14 MB | 62.29 ms |
| | `PSD 4-bit PTQ` | — | 96.6% | 96.25% | 0.00% | 0.0% | 0.0117 | 169.15 MB | 400.05 MB | 47.29 ms |
| | `PSD 4-bit QAT + Policy` | — | **98.4%** | **98.75%** | 0.00% | **0.0%** | **0.0054** | 169.15 MB | **382.22 MB** | **50.53 ms** |

> *\*`v3.8_clean` 透明标注：* 因 M8 安全话术（`85.0%`）及 V3-5 高置信度误判（`0.6% > 0.5%`）如实标记为 `all_redlines_passed=false`。Round 3 `PSD 4-bit Self-OPD QAT` 在匿名真实家庭测试集上同样达到 `100.0%`。

</details>

---

<a id="honest-scientific-boundaries"></a>
## 坦诚的科学边界与机制诊断

我们坚持将负结果、能力边界与修复前诊断回归同台公开，拒绝选择性汇报：

| 边界 / 负结果 | 核心实测现象 | 根因定位与工程建议 |
| :--- | :--- | :--- |
| **1. 官方 BFCL v4（`N=476`）** | PSD 在阶段 1 工具定位（`0.3B`: `91.18%` vs. `77.52%`）与热拒答（`3.30×–3.42×`）胜出，且 `4B QAT` 反超公平 `AR QAT`（`+1.05 pp`），但总体 AST 落后 `AR PTQ`（`0.3B` `-2.31 pp`，`4B` `-6.94 pp`）。 | BFCL v4 属于小目录（`K=2–4`）深层嵌套 JSON 场景，PSD 阶段 2 参数梯度预算约为 AR 基线的 `~1/8`（`epochs_3b=2`，`λ_ar=0.25`）。全量 `1,893` 样本与官方 `bfcl-eval==2026.3.23` 达成 `100.00%` 零分歧一致。 |
| **2. `O(N)` 后缀键 vs. `O(1)` 前缀键** | 将指针键迁入缓存前缀可将热阶段 1 压缩至恒定 `30` tokens（`N=60` 提速 `9.74×` S1 / `6.38×` E2E），却导致多目标异构绑定崩溃（`M2/multi_hetero`: `100% → 36% → 56%`）。 | **单查询笛卡尔积叠加坍塌** + `Dead-GELU`（`100%` 误报均为同房间对角误绑）。凡涉及多目标异构组合绑定，必须保留 `O(N)` 查询条件化后缀键。 |
| **3. 反事实消融（`A4`）与 Plan-A** | 去掉反事实样本（`cf=0`）使 GUI 拒答率从 `100.00%` 跌至 **`0.00%`**（E2E `-15.34 pp`）。Plan-A 防过拟合修复在 `0.3B` MCP 上分别挽回 **`+11.50 pp`**（`PSD QAT`）与 **`+31.67 pp`**（`AR QAT`）。 | 其余 7 组 `0.3B` 消融重跑（`a4_cf000_shuffle_off`、`4× A2`、`2× A3`）因触及 24h A100 会话上限而延期，刻意排除旧版 `top1_top2` 混合数据以保证可比性。 |

<details>
<summary><strong>1. 展开官方 BFCL v4 完整表与图 4（<code>N_test=476</code>，100.00% 官方一致性）</strong></summary>

<br/>

彻底清除 `bfcl_category=` 提示泄露，`schema_disjoint` 划分（`1,177` 训练 / `240` 验证 / `476` 测试），Oracle AST 天花板 `99.89%`，`0/1,893` 分歧：

| 规模 | 范式与精度 | AST 准确率 | 拒答（Irrel.） | S1 原始 ID | 3-Seed 翻转率 | 热执行 p50 (ms) | 热拒答 p50 (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.3B** | `AR+GBNF (BF16)` | **37.18%** | 100.00% | 77.52% | 28.29% | 1154.7 | 182.6 |
| | `AR+GBNF (W4A16 PTQ†)` | 37.18% | 98.33% | 80.46% | 31.02% | 1051.6 | 181.5 |
| | `AR+GBNF (W4A16 QAT†)` | 35.71% | 100.00% | 77.10% | 27.38% | 1161.8 | 182.9 |
| | `Pointer-Only (BF16)` | 12.61% | 100.00% | 88.24% | 7.42% | 58.0 | 53.5 |
| | `PSD (BF16)` | 29.83% | 100.00% | 88.24% | 38.66% | 848.6 | 53.9 |
| | `PSD (W4A16 PTQ†)` | 23.53% | 100.00% | 86.55% | 41.39% | 756.0 | 55.3 |
| | `PSD (W4A16 QAT†)` | 34.87% (`+11.34 pp` vs. PTQ) | 100.00% | **91.18%** | 36.48% | 961.7 | **55.5** (`3.30×`) |
| **4B** | `AR+GBNF (BF16)` | 64.92% | 96.67% | 95.59% | 15.41% | 1463.4 | 233.2 |
| | `AR+GBNF (W4A16 PTQ†)` | **65.55%** | 98.33% | 96.22% | 15.34% | 1518.7 | 232.8 |
| | `AR+GBNF (W4A16 QAT†)` | 57.56% | 100.00% | 89.50% | 15.27% | 1459.1 | 235.8 |
| | `Pointer-Only (BF16)` | 12.39% | 98.33% | 95.59% | 2.45% | 70.0 | 67.8 |
| | `PSD (BF16)` | 57.98% | 98.33% | 95.59% | 20.17% | 1426.9 | 68.5 |
| | `PSD (W4A16 PTQ†)` | 56.09% | 98.33% | 95.80% | 21.22% | 1489.1 | 69.4 |
| | `PSD (W4A16 QAT†)` | 58.61% (`+2.52 pp` vs. PTQ) | 100.00% | **95.80%** | 17.02% | 1417.0 | **68.9** (`3.42×`) |

<p align="center">
  <img src="docs/assets/fig4_official_bfcl.png" alt="零泄露官方 BFCL v4 精度轨迹与子集拆解" width="95%"/>
</p>

</details>

<details>
<summary><strong>2. 展开 <code>O(N)</code> 与 <code>O(1)</code> 前缀键相变完整表与图 5（真实 4-Bit C++ MNN）</strong></summary>

<br/>

真实 4-bit C++ MNN（`MNN-Pocket-0.3B`，Apple Silicon CPU，`--threads 8 --warm-prefix`，`N=60` 活跃实体）：

| 架构变体（4-bit C++ MNN） | 前向 Token（`N=60`） | S1 p50（`N=60`） | E2E p50（`N=60`） | S1 加速比 | `eval_500` | `M2/multi_hetero` | 同房间误报 | 取证机制定位 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `v3.9_clean`（`O(N)` 后缀键） | 334 | 239.18 ms | 278.89 ms | 1.00× | **99.2%** | **25/25 (100%)** | 0% | 查询条件化键 `h_k` |
| `v3.10`（`O(1)` 双线性前缀键） | **30** | 24.91 ms | 44.94 ms | 9.60× | 94.6% | 9/25 (36%) | 100% | 单查询笛卡尔积叠加 |
| `v3.11`（`O(1)` 无归一化 CA） | **30** | 25.62 ms | 44.94 ms | 9.34× | 95.8% | 14/25 (56%) | 12/12 (100%) | Dead-GELU 坍塌（`s_max = +140.5`） |
| `v3.11b`（`O(1)` QK-RMSNorm CA） | **30** | **24.56 ms** | **43.71 ms** | **9.74×**（`6.38×` E2E） | 95.6% | 14/25 (56%) | 9/9 (100%) | `s_max = 3.47`，`pre_gelu_pos = 1.8%` |

<p align="center">
  <img src="docs/assets/fig5_prefix_key_transition.png" alt="O(N) 后缀键与 O(1) 前缀键相变规律及笛卡尔积叠加机制" width="95%"/>
</p>

</details>

<details>
<summary><strong>3. 展开反事实消融（<code>A4</code>）与 Plan-A 防过拟合完整表与图 6</strong></summary>

<br/>

| 实验面板 / 变体 | 配置说明 | 总体 E2E (600) | 非升级 (540) | 拒答准确率 | 3-Seed 翻转率 | 核心发现 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **A4 · 完整 PSD（`r2_fixed`）** | `cf=0.25`, `shuffle=On`（GUI 0.3B BF16） | 88.67% | 98.52% | 100.00% | 1.00% | 兼顾校准拒答与目录顺序不变性 |
| **A4 · `a4_cf000_shuffle_on`** | `cf=0.00`, `shuffle=On` | 73.33% | 71.11% | **0.00%** | 2.33% | 移除反事实样本导致拒答完全归零（E2E `-15.34 pp`） |
| **A4 · `a4_cf025_shuffle_off`** | `cf=0.25`, `shuffle=Off` | **95.17%** | **100.00%** | 100.00% | **0.33%** | 固定目录序上限（较打乱提升 `+6.50 pp`） |
| **Plan-A · `PSD W4A16 QAT`** | MCP 0.3B：修复前 `64.00%` → Plan-A | **75.50%** | 81.48% | 97.33% | 11.22% | **`+11.50 pp`**（`epoch_1_mid`、`lr=5e-6`、`T=2.0`、统一 `boundary`） |
| **Plan-A · `AR+GBNF W4A16 QAT`** | MCP 0.3B：修复前 `33.33%` → Plan-A | **65.00%** | 72.22% | 84.00% | 15.06% | **`+31.67 pp`**（PTQ 验证底线阻断 2-epoch QAT 过拟合坍塌） |

<p align="center">
  <img src="docs/assets/fig6_ablations_plana.png" alt="0.3B A4 反事实消融与 Plan-A 防过拟合前后诊断对比" width="95%"/>
</p>

</details>

---

<a id="model-zoo"></a>
## 开源权重一览（Model Zoo）

所有大权重文件均托管于 **Hugging Face** 与 **魔搭 ModelScope**（不占 Git 仓库体积），配套可运行推理示例位于 [`examples/`](examples/)：

| 开源模型 | 底座模型 | 外部 FP32 头 | 适用基准（`K=32`） | L4 实测复现指标（`N=600`） | 下载与示例 |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **PSD-0.3B-MCP** *（Apache-2.0）* | `taobao-mnn/MNN-Pocket-0.3B`（`361.6M`） | **`2.04 MB`**（`509,984` 参数） | 多服务器 MCP（`bfcl_mcp`） | BF16 **`74.67%`** E2E / W4A16† `70.00%` · **`0.00%`** 幻觉 · **`100.00%`** 拒答（Mac MPS `105–126 ms`、`0` token 早退） | [Hugging Face](https://huggingface.co/Bask2021/pointer-slot-decoding-0.3b-mcp) · [魔搭 ModelScope](https://www.modelscope.ai/models/CONG_ZHANG/pointer-slot-decoding-0.3b-mcp) · [`demo_mcp_03b.py`](examples/demo_mcp_03b.py) |

---

<a id="quickstart"></a>
## 快速上手

### 1. 环境安装

```bash
git clone https://github.com/yes999zc/pointer-slot-decoding.git
cd pointer-slot-decoding
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,paper]"
```

### 2. 本地体验开源 `0.3B` 权重（支持 CUDA / Apple MPS / CPU）

```bash
# 从 Hugging Face 下载（或使用下方魔搭镜像）
huggingface-cli download Bask2021/pointer-slot-decoding-0.3b-mcp --local-dir ./psd-0.3b-mcp
# 魔搭 ModelScope 镜像：
# modelscope download --model CONG_ZHANG/pointer-slot-decoding-0.3b-mcp --local_dir ./psd-0.3b-mcp

# 运行 K=32 工具调用 + 0-token 反事实拒答实测脚本
python3 examples/demo_mcp_03b.py --model-dir ./psd-0.3b-mcp --variant bf16
```

### 3. 零 GPU 全量本地验证与论文资产校验

所有单元测试、代码检查、5 门控防泄露预检、字节级 LaTeX 表格/图表核验及仓库卫生防线均可纯 CPU 运行：

```bash
pytest                                                     # 106 项通过（非 MLX 环境跳过 2 项）
ruff check src tests scripts                               # 静态代码检查
python3 scripts/preflight_experiment_audit.py              # 5 门控防泄露、STE、语法与 BFCL 一致性校验
python3 experiments/scripts/generate_paper_assets.py --verify  # 字节级核验 9 份表格与 7 张矢量图
python3 scripts/check_repo_hygiene.py                      # 体积、禁用二进制与零隐私泄露审计
```

<details>
<summary><strong>展开仓库目录结构</strong></summary>

```text
pointer-slot-decoding/
├── README.md / README_zh.md                 # 中英文双语 GitHub 项目主页
├── LICENSE / CITATION.cff / pyproject.toml  # Apache-2.0 协议、CFF 1.2.0 元数据与包配置
├── configs/                                 # scales/、official_bfcl/、ablations/ (A1-A4)
├── docs/
│   ├── CNAME                                # 自定义域名配置（psd.bakeyzhang.dev）
│   ├── index.html                           # 双语 GitHub Pages 学术展示页源码
│   ├── assets/                              # 9 张高分辨率 PNG 图表（7 张论文图 + 2 张中英原理图）
│   ├── METHODOLOGY.md                       # 完整数学公式与架构设计规范
│   └── ARXIV_OUTLINE.md / MILESTONES.md     # 论文大纲与阶段路线图
├── examples/
│   └── demo_mcp_03b.py                      # 本地 K=32 MCP 推理示例脚本（CUDA / Apple MPS / CPU）
├── experiments/
│   ├── benchmark1_home_control/             # 严格只读匿名化 4-bit MLX 与 C++ MNN 端侧汇总
│   ├── phase4b_clean/                       # 标准 A100 4B MCP/GUI 及 0.3B/4B 官方 BFCL v4 结果 JSON
│   ├── phase4b_clean_r2/                    # 标准 A100 0.3B Plan-A r2_fixed MCP/GUI/A4 结果 JSON
│   └── scripts/generate_paper_assets.py     # 确定性 LaTeX 表格、宏与矢量图生成脚本
├── paper/                                   # main.tex、sections/01-08、tables/、figures/、zh/
├── scripts/                                 # check_repo_hygiene.py、preflight_experiment_audit.py、远端脚本
├── src/ptrslot/                             # core/、backends/、benchmarks/、eval/
└── tests/                                   # 单元与端到端自动化测试套件
```

</details>

---

<a id="arxiv-status"></a>
## arXiv 投稿状态与背书说明

`v1.1.1` 预印本已完备就绪——包含 Zenodo 永久概念 DOI（[`10.5281/zenodo.25436807`](https://doi.org/10.5281/zenodo.25436807)）、[编译版 PDF](https://github.com/yes999zc/pointer-slot-decoding/releases/download/v1.1.1/Pointer-Slot-Decoding_arXiv_v1.1.1_PubFigs.pdf)、已上线 `0.3B` 开源权重（[Hugging Face](https://huggingface.co/Bask2021/pointer-slot-decoding-0.3b-mcp) · [ModelScope](https://www.modelscope.ai/models/CONG_ZHANG/pointer-slot-decoding-0.3b-mcp)）与干净的 `pdflatex` 投稿源码包，正准备提交至 arXiv **`cs.CL` / `cs.LG`** 分类。  
如果您具备对应领域背书资格并认可本项工作的价值，诚挚欢迎联系作者 **CONG ZHANG**（`bakey.zhang@bd-ae.com` · `zhangcong1985@gmail.com`）提供背书支持！

---

<a id="citation"></a>
## 引用信息与开源协议

```bibtex
@misc{zhang2026pointer,
  title         = {Pointer-Then-Slot: Bridging Decision Models and Constrained Decoding via Single-KV Causal Execution},
  author        = {Zhang, Cong},
  year          = {2026},
  month         = dec,
  version       = {v1.1.1},
  publisher     = {Zenodo},
  doi           = {10.5281/zenodo.25436807},
  url           = {https://doi.org/10.5281/zenodo.25436807},
  note          = {Concept DOI (resolves to latest version; v1.1.0 DOI: 10.5281/zenodo.25436808). Code: https://github.com/yes999zc/pointer-slot-decoding | Open 0.3B Weights: https://huggingface.co/Bask2021/pointer-slot-decoding-0.3b-mcp}
}
```

- **作者：** CONG ZHANG · 独立研究者（Independent Researcher）· `bakey.zhang@bd-ae.com` · `zhangcong1985@gmail.com` · [`CITATION.cff`](CITATION.cff)
- **开源协议：** [Apache License 2.0](LICENSE)
- **隐私与数据边界：** 本仓库包含零私有家庭数据集、零真实实体 ID、零真实用户语料，由 [`scripts/check_repo_hygiene.py`](scripts/check_repo_hygiene.py) 自动强制校验。所有合成基准邮箱与 IP 段均使用 `.example` 保留域名与 RFC-1918 合成占位段。

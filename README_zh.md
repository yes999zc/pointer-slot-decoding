<div align="center">

# Pointer-Slot Decoding (PSD)

### *面向量化与多工具智能体的单骨干、单 KV 缓存统一结构化执行架构*

**[English](README.md) | [简体中文](README_zh.md)**

<p>
  <a href="https://doi.org/10.5281/zenodo.25436807"><img src="https://zenodo.org/badge/github/1503899180.svg" alt="Zenodo DOI"></a>
  <a href="#arxiv-status"><img src="https://img.shields.io/badge/arXiv-In_Progress-B31B1B.svg?logo=arxiv&logoColor=white" alt="arXiv 进行中"></a>
  <a href="https://github.com/yes999zc/pointer-slot-decoding/releases/download/v1.1.0/Pointer-Slot-Decoding_arXiv_v1.1.0_PubFigs.pdf"><img src="https://img.shields.io/badge/Paper_PDF-v1.1.0-0D9488.svg?logo=adobeacrobatreader&logoColor=white" alt="论文 PDF v1.1.0"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-2563EB.svg" alt="Apache-2.0 协议"></a>
</p>

<p>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB.svg?logo=python&logoColor=white" alt="Python 3.11+"></a>
  <a href="#main-results"><img src="https://img.shields.io/badge/Verified_Scales-0.3B_%26_4B-4F46E5.svg" alt="实证规模 0.3B & 4B"></a>
  <a href="#quickstart"><img src="https://img.shields.io/badge/Pytest-105_Passed-16A34A.svg?logo=pytest&logoColor=white" alt="Pytest 105 项通过"></a>
  <a href="#news-roadmap"><img src="https://img.shields.io/badge/Open_Weights-0.3B_MCP_(Coming_Soon)-D97706.svg?logo=huggingface&logoColor=white" alt="开源权重即将发布"></a>
</p>

**[论文 PDF](https://github.com/yes999zc/pointer-slot-decoding/releases/download/v1.1.0/Pointer-Slot-Decoding_arXiv_v1.1.0_PubFigs.pdf) · [核心亮点](#key-highlights) · [主要结果](#main-results) · [方法架构](#architecture) · [快速上手](#quickstart) · [引用信息](#citation) · [English](README.md)**

<br/>

<img src="docs/assets/fig1_architecture.png" alt="指针-槽位解码（PSD）单骨干、单 KV 缓存统一架构" width="96%"/>

<p><em><strong>指针-槽位解码（Pointer-Slot Decoding, PSD）</strong>在单个标准因果骨干与同一份共享 KV 缓存内桥接了“仅预填充决策模型”与“语法受限自回归解码”——零自定义 2D 掩码、零词表扩展，并在拒答（<code>abstain</code>）/ 升级澄清（<code>escalate</code>）时实现 0 生成 token 早退。</em></p>

<br/>

<img src="docs/assets/psd_how_it_works_zh.png" alt="Pointer-Slot Decoding (PSD) 怎么工作？—— 4 大模块 + 1 份缓存" width="96%"/>

<p><em><strong>一张图看懂（大白话版）：</strong>1 个基础 LLM 只读一遍指令和工具清单，把记忆存进 1 份共用 KV Cache；超轻 2–6 MB 外挂头立刻选出工具并决定执行还是直接停（0 字早退）；如果要执行，同一个 LLM 直接复用刚才的记忆填入短 JSON 参数，绝不重读第二遍、0% 编造工具名。</em></p>

</div>

---

<a id="news-roadmap"></a>
## 动态与路线图

- **`2026-12-20` · Zenodo 永久 DOI 正式签发：** 概念 DOI（永久指向最新版）[`10.5281/zenodo.25436807`](https://doi.org/10.5281/zenodo.25436807) 与 `v1.1.0` 版本 DOI [`10.5281/zenodo.25436808`](https://doi.org/10.5281/zenodo.25436808) 均已上线。
- **`2026-12-20` · `v1.1.0`（`PubFigs`）正式发布：** 包含原生 LaTeX TikZ 架构图、发表级矢量实验图、[编译版论文 PDF（`v1.1.0`）](https://github.com/yes999zc/pointer-slot-decoding/releases/download/v1.1.0/Pointer-Slot-Decoding_arXiv_v1.1.0_PubFigs.pdf) 以及 [中文精读版全文](paper/zh/Pointer-Slot-Decoding_中文精读版_v1.1.md)。
- **`进行中` · arXiv 预印本投稿（`cs.CL` / `cs.LG`）：** 干净的 `pdflatex` 源码投稿包已就绪，诚挚欢迎具备资格的学者提供 arXiv 背书（详见 [arXiv 状态与背书说明](#arxiv-status)）。
- **`进行中` · 开源权重发布（`0.3B MCP + PSD`）：** 正在训练并打包可验证的 `MNN-Pocket-0.3B` PSD 权重（BF16 + W4A16 QAT + FP32 外部头），即将上线 Hugging Face。

---

<a id="key-highlights"></a>
## 为什么需要 PSD？核心亮点

当前 LLM 智能体的结构化执行长期割裂为两条不完备路线：**仅预填充决策模型**（0 输出 token，但无法输出自由形态 JSON 参数或重复多工具调用链）与**自回归受限解码**（语法合法，但在小模型上面临严重的近邻前缀混淆、目录排列翻转以及低比特量化脆弱性）。**PSD 在单份 KV 缓存内将二者合二为一：**

- **大型近邻目录（`K = 32–36`）大幅领先：** 在 `0.3B` 规模下，PSD 在全部精度上超越公平全参数 `AR+GBNF`——`0.3B` MCP W4A16 QAT 领先 **`+10.50 pp`**（`75.50%` vs. `65.00%`），`0.3B` GUI QAT 领先 **`+7.00 pp`**（`88.00%` vs. `81.00%`）。在 `4B` 规模下，`PSD QAT` 在 MCP 上超越公平 `AR+GBNF QAT` 达 **`+6.17 pp`**（`97.17%` vs. `91.00%`，三随机种子翻转率 `2.17%` vs. `7.78%`），在 GUI 上取得 **`100.00%`（`540/540`）** 非升级准确率、**`0.00%`** 三随机种子翻转率与 **`0.0065`** 折外校准误差（OOF ECE）。
- **更快热执行与 0-Token 拒答早退：** 在 W4A16 QAT 下实现 **`2.36×–2.58×`** 热 GUI 执行加速（`4B` 阶段 2 平均仅 `2.97` vs. `11.88` tokens；`0.3B` 为 `3.19` vs. `12.66`），并在全部 `0.3B–4B` 跨领域基准上实现 **`3.05×–3.42×`** 热拒答早退加速（**0 个阶段 2 解码 token**）。
- **真实打包 4-Bit 端侧部署（`169 MB`）：** 在真实打包 4-bit Apple MLX（磁盘 **`169.14 MB`**、峰值 RSS `395.69 MB`、热 p50 `51.55 ms`、`eval_120` 端到端 **`95.00%` 原始 / `98.33%` 修复后**、`100.00%` 实体精确率、`0.00%` 翻转率）与真实 4-bit C++ MNN CPU（`eval_500` 达 `99.2%`，异构 3–4 设备指令 `25/25` 全对）完成实测验证。
- **零幻觉与量化不对称性抑制：** 全部 PSD 评测行均实现 **`0.00%`** 越界实体幻觉；彻底规避 4-bit PTQ 下无约束 0.3B AR 幻觉 **`3.0×`** 激增（`3.33% → 10.00%`）及 Trie 掩码下的 `84.6%` 近邻兄弟混淆，同时 FP32 外部头极度轻量（`0.3B` 仅 `2.04 MB`；`4B` 仅 `5.90 MB`，占骨干参数 `0.0367%`）。

<p align="center">
  <img src="docs/assets/fig_diagnosis.png" alt="实证诊断：量化不对称性与动态 Trie 近邻前缀坍塌" width="92%"/>
</p>
<p align="center"><em><strong>实证诊断（基准 #1，<code>eval_120</code>，真实 4-bit Apple MLX）：</strong> 4-bit PTQ 使无约束 0.3B AR 实体幻觉激增 3.0 倍（<code>3.33% → 10.00%</code>）、三随机种子翻转率飙升至 <code>45.0%</code>，而双线性指针头稳守 <code>96.7%</code>（<code>0.0%</code> 幻觉）。引入 Trie 掩码虽能清零幻觉，却将 Qwen3-0.6B 残余设备错误的 <code>84.6%</code>（<code>11/13</code>）挤压为同域近邻混淆。</em></p>

---

<a id="architecture"></a>
## 方法架构

PSD 运行在标准因果解码器（`MNN-Pocket-0.3B` 或 `Qwen3-4B`）之上，**零自定义 2D 注意力掩码**、**零词表扩展**（复用词表既有保留控制 token，并对不可信输入做确定性转义以杜绝哨兵注入）：

1. **阶段 1A — 可缓存目录前缀与带标签选项哨兵：** 对目录前缀（`STATE + Header + #0..#(K-1)`）进行比特级一致的热 KV 缓存复用，随后追加转义查询与**带标签选项哨兵**（`<|box_start|>#i id [label]<|box_end|>`），通过轻量级 FP32 **单位 RMSNorm 多标签指针头**（`0.3B`：`2.04 MB`；`4B`：`5.90 MB` / `0.0367%`）对 `NONE` 与全部 $K$ 个候选独立打分。
2. **阶段 1B — 多槽位边界间隔（$\Delta_{\text{bnd}}$）级联门：** 在严格因果 `entity_first` 序列中，紧凑 FP32 级联 MLP 接收 `RMS(h_rt)`、指针概率统计、激活槽位数及多槽位边界间隔 $\Delta_{\text{bnd}} = \min(\mathcal{H}) - \max(\mathcal{M})$，输出 `exec` / `abstain` / `escalate` 路由。判定为 `abstain` 或 `escalate` 时以 **0 生成 token** 立即早退。
3. **阶段 2 — 单 KV 执行器钉住槽位受限解码：** 判定为 `exec` 时，运行时零重算直接复用阶段 1 KV 缓存，由执行器确定性钉住选中槽位 ID（支持单次 `#05={...}`、并行多工具与同工具重复数组 `#05=[{...},{...}]`），仅对极短的参数片段执行语法受限解码（`BPE-safe Trie` 或 `BalancedJSON`）。
4. **反事实训练与非对称 QAT 稳定协议：** 融合 `25%` 等长候选删减反事实样本、训练期动态目录打乱、阶段 3B 指针-KL 锚定联合微调，以及阶段 3C 未冻结 FP32 阶段 1 头部的 W4A16 STE 反向 KL Self-OPD QAT。完整数学推导详见 [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md)。

---

<a id="main-results"></a>
## 主要结果

下文全部数值与 [`paper/tables/*.tex`](paper/tables/) 及 [`paper/tables/generated_macros.tex`](paper/tables/generated_macros.tex) 保持 **100% 字节级数值一致**（`v1.0_Clean_03B_4B` 干净评测范围：零 `8B` 数据行、零提示泄露，全部受限与 PSD 行均实现 `0.00%` 幻觉）。

### 1. 同机单卡跨领域干净基准（`NVIDIA A100-SXM4-40GB`）

在 `MNN-Pocket-0.3B`（Plan-A `r2_fixed`）与 `Qwen3-4B`（`bf16_sr_full` QAT）上进行公平全参数 W4A16 QAT 预算对齐与 `torch.cuda.synchronize()` 同步三切片延迟评测：

| 基准与模型规模 | 范式与精度 | 总体 E2E (600) | 非升级 Non-Esc (540) | 3-Seed 翻转率 | OOF ECE | 热执行 p50 (ms) | 热拒答 p50 (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **MCP ($K=32$) · 0.3B** | `AR+GBNF (BF16)` | 71.67% | 78.89% | 17.72% | 0.1981 | 1265.6 | 211.8 |
| | `AR+GBNF (W4A16 PTQ†)` | 65.00% | 72.22% | 15.06% | 0.2637 | 1262.7 | 207.6 |
| | `AR+GBNF (W4A16 QAT†)` | 65.00% | 72.22% | 15.06% | 0.2637 | 1267.5 | 207.5 |
| | `Pointer-Only (BF16)` | 24.83% | 27.59% | 7.17% | 0.6718 | 69.3 | 69.0 |
| | `PSD (BF16)` | **78.67%** | **87.41%** | 8.89% | 0.1338 | 981.0 | 63.7 |
| | `PSD (W4A16 PTQ†)` | 72.67% | 80.74% | 9.39% | 0.1743 | 1200.5 | 64.9 |
| | `PSD (W4A16 QAT†)` | **75.50%** | 81.48% | 11.22% | 0.1655 | 1312.5 | **68.0** (`3.05×`) |
| **MCP ($K=32$) · 4B** | `AR+GBNF (BF16)` | **97.67%** | 97.41% | 3.06% | 0.0138 | 1469.7 | 238.5 |
| | `AR+GBNF (W4A16 PTQ†)` | 96.83% | 96.48% | 3.61% | 0.0204 | 1452.8 | 236.8 |
| | `AR+GBNF (W4A16 QAT†)` | 91.00% | 90.00% | 7.78% | 0.0124 | 1454.7 | 239.3 |
| | `Pointer-Only (BF16)` | 32.00% | 27.78% | 3.67% | 0.6624 | 72.7 | 73.8 |
| | `PSD (BF16)` | 95.83% | **98.70%** | 3.17% | 0.0251 | 1257.0 | 72.7 |
| | `PSD (W4A16 PTQ†)` | 96.17% | 98.33% | 3.78% | 0.0283 | 1273.2 | 74.5 |
| | `PSD (W4A16 QAT†)` | **97.17%** | 96.85% | **2.17%** | 0.0283 | 1291.4 | **74.3** (`3.22×`) |
| **GUI ($K=36$) · 0.3B** | `AR+GBNF (BF16)` | 80.50% | 89.44% | 2.06% | 0.1743 | 604.6 | 206.1 |
| | `AR+GBNF (W4A16 PTQ†)` | 81.00% | 90.00% | 2.17% | 0.1503 | 627.1 | 207.9 |
| | `AR+GBNF (W4A16 QAT†)` | 81.00% | 90.00% | 2.50% | 0.1689 | 611.0 | 209.0 |
| | `Pointer-Only (BF16)` | 48.50% | 53.89% | 0.89% | 0.3905 | 63.2 | 62.8 |
| | `PSD (BF16)` | **88.67%** | **98.52%** | 1.00% | 0.0588 | 228.7 | 63.2 |
| | `PSD (W4A16 PTQ†)` | 87.50% | 97.22% | 1.89% | 0.0687 | 236.8 | 64.9 |
| | `PSD (W4A16 QAT†)` | **88.00%** | 97.78% | 1.61% | 0.0775 | **237.1** (`2.58×`) | **64.4** (`3.25×`) |
| **GUI ($K=36$) · 4B** | `AR+GBNF (BF16)` | 94.33% | 99.44% | 2.06% | 0.0495 | 617.6 | 230.6 |
| | `AR+GBNF (W4A16 PTQ†)` | 90.00% | 99.07% | 2.89% | 0.0909 | 611.7 | 225.2 |
| | `AR+GBNF (W4A16 QAT†)` | **98.50%** | 98.33% | 1.00% | 0.0219 | 614.3 | 228.7 |
| | `Pointer-Only (BF16)` | 53.17% | 55.00% | 1.56% | 0.4275 | 71.7 | 72.7 |
| | `PSD (BF16)` | 93.50% | 99.81% | 1.17% | 0.0242 | 258.0 | 71.4 |
| | `PSD (W4A16 PTQ†)` | 91.67% | 98.52% | 1.11% | 0.0394 | 256.6 | 72.8 |
| | `PSD (W4A16 QAT†)` | 95.17% | **100.00%** | **0.00%** | **0.0065** | **259.9** (`2.36×`) | **71.6** (`3.20×`) |

> **† 量化来源与切片透明披露：**
> - **CUDA 量化说明：** 上述全部 CUDA W4A16 PTQ/QAT 行均采用 **`simulated_bf16_fake_quant`**（BF16 算力下的 group-64 仿射伪量化，`is_real_int4_kernel=False`）与纯 Python 参考语法掩码。真实打包 4-bit 硬件内核（`is_real_int4_kernel=True`）由下方 Apple MLX 与 C++ MNN 端侧实验独立验证。
> - **非升级切片（`N=540`）透明说明：** 剔除了 60 条基于 2 组固定模板生成的合成 `escalate` 样本。在 `4B` GUI 上，`AR+GBNF QAT` 依靠在该 60 条模板上的 `100.00%` 记忆领跑总体（`98.50%`），而 `PSD QAT` 在真实执行与拒答查询上取得 **`100.00%`（`540/540`）**、**`0.00%`** 三随机种子翻转率、**`0.0065`** OOF ECE 以及 **`2.36×`** 热执行提速（阶段 2 平均仅 `2.97` vs. `11.88` tokens）。

<p align="center">
  <img src="docs/assets/fig2_cross_domain_03b_4b.png" alt="0.3B 至 4B 跨领域精度-延迟帕累托前沿" width="95%"/>
</p>
<p align="center"><em><strong>图 2 — 跨领域精度-延迟帕累托前沿（<code>0.3B → 4B</code>，A100-40GB）：</strong> 无论是未见 MCP 服务器（<code>K=32</code>）还是未见 GUI 应用（<code>K=36</code>），PSD 均将曲线显著推向左上方最优区域（更高非升级准确率、更低热执行延迟）。</em></p>

<p align="center">
  <img src="docs/assets/fig3_latency_3slice.png" alt="A100-40GB 同步三切片热延迟对比" width="95%"/>
</p>
<p align="center"><em><strong>图 3 — 同步三切片热延迟拆解（A100-40GB，W4A16 QAT）：</strong> 严格隔离 <code>exec_matched_catalog</code> 与 <code>abstain_early_exit</code> 后，PSD 在 GUI 上展现 <code>2.36×–2.58×</code> 热执行提速（阶段 2 token 减少约 4 倍），并在全任务与全尺度上实现稳定的 <code>3.05×–3.42×</code> 零 token 拒答早退。</em></p>

### 2. 真实打包 4-Bit 端侧智能家居控制（`is_real_int4_kernel=True`，Apple MLX）

基于 `MNN-Pocket-0.3B`（`2.04 MB` FP32 外部头，真实打包 4-bit `real_int4_mlx`）的严格只读匿名化端侧汇总指标：

| 评测快照 | 运行时变体（真实 MLX） | 原始 E2E | 修复后 E2E | 实体 / M1 | 幻觉率 | 3-Seed 翻转率 | OOF ECE | 磁盘占用 | 峰值 RSS | 热 p50 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Round 3 `eval_120`** *（10 工具）* | `PSD BF16` | 91.67% | 95.00% | 96.67% | 0.00% | 4.17% | 0.0379 | 584.13 MB | 824.92 MB | 61.93 ms |
| | `PSD 4-bit PTQ` | 90.83% | 94.17% | 95.83% | 0.00% | 6.67% | 0.0480 | 169.14 MB | 397.84 MB | 52.62 ms |
| | `PSD 4-bit Self-OPD QAT` | **95.00%** | **98.33%** | **100.00%** | 0.00% | **0.00%** | **0.0183** | 169.14 MB | 395.69 MB | **51.55 ms** |
| **阶段快照 `v3.8_clean` `eval_500`*** *（17 工具）* | `PSD BF16` | — | 97.8% | 98.75% | 0.00% | 0.0% | 0.0114 | 584.14 MB | 851.14 MB | 62.29 ms |
| | `PSD 4-bit PTQ` | — | 96.6% | 96.25% | 0.00% | 0.0% | 0.0117 | 169.15 MB | 400.05 MB | 47.29 ms |
| | `PSD 4-bit QAT + Policy` | — | **98.4%** | **98.75%** | 0.00% | **0.0%** | **0.0054** | 169.15 MB | **382.22 MB** | **50.53 ms** |

> *\*`v3.8_clean` 透明标注：* 该快照因 M8 安全话术（`85.0%`）及 V3-5 高置信度误判（`0.6% > 0.5%`）如实标记为 `all_redlines_passed=false`。Round 3 `PSD 4-bit Self-OPD QAT` 在匿名真实家庭测试集上同样达到 `100.0%`。

---

<a id="honest-scientific-boundaries"></a>
## 坦诚的科学边界与机制诊断

我们坚持将负结果、能力边界与修复前诊断回归同台公开，拒绝选择性汇报。

### 1. 官方 BFCL v4 能力边界（`N_test=476`，与官方评测器 `100.00%` 一致）

彻底清除 `bfcl_category=` 提示泄露，严格执行 `schema_disjoint` 划分（`1,177` 训练 / `240` 验证 / `476` 测试），并在全部 `1,893` 样本上与 Berkeley 官方 `bfcl-eval==2026.3.23` 达到 **`100.00%` 零分歧一致性**（Oracle AST 天花板 `99.89%`）：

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

> **坦诚剖析 BFCL v4 总体 AST 差距：** PSD 在阶段 1 工具定位上匹配或超越 `AR+GBNF`（`0.3B`：`91.18%` vs. `77.52%`；`4B`：`95.80%` vs. `95.59%` BF16），Self-OPD QAT 分别挽回 `+11.34 pp`（`0.3B`）与 `+2.52 pp`（`4B`，反超公平 `AR+GBNF QAT` 达 `+1.05 pp`），且热拒答提速 `3.30×–3.42×`。然而在总体 AST 上，PSD 落后于 `AR+GBNF PTQ`（`0.3B` `-2.31 pp`，`4B` `-6.94 pp`），根因在于 BFCL v4 属于小目录（`K=2–4`）深层嵌套 JSON 场景，而 PSD 阶段 2 参数梯度预算仅约为 AR 基线的 **`~1/8`**（`epochs_3b=2`，$\lambda_{\text{ar}}=0.25$），同时还需适配紧凑数组槽位格式（`#05=[{...},{...}]`）。

<p align="center">
  <img src="docs/assets/fig4_official_bfcl.png" alt="零泄露官方 BFCL v4 精度轨迹与子集拆解" width="95%"/>
</p>

### 2. $O(N)$ 后缀键 vs. $O(1)$ 前缀键相变规律（负结果与取证机制，4-Bit C++ MNN）

真实 4-bit C++ MNN 端侧实验（`MNN-Pocket-0.3B`，Apple Silicon CPU，`--threads 8 --warm-prefix`，`N=60` 活跃目录实体）揭示了根本性的架构相变：

| 架构变体（4-bit C++ MNN） | 前向 Token ($N=60$) | S1 p50 ($N=60$) | E2E p50 ($N=60$) | S1 加速比 | `eval_500` | `M2/multi_hetero` | 同房间误报 | 取证机制定位 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `v3.9_clean`（$O(N)$ 后缀键） | 334 | 239.18 ms | 278.89 ms | 1.00× | **99.2%** | **25/25 (100%)** | 0% | 查询条件化键 $h_k$ |
| `v3.10`（$O(1)$ 双线性前缀键） | **30** | 24.91 ms | 44.94 ms | 9.60× | 94.6% | 9/25 (36%) | 100% | 单查询笛卡尔积叠加 |
| `v3.11`（$O(1)$ 无归一化 CA） | **30** | 25.62 ms | 44.94 ms | 9.34× | 95.8% | 14/25 (56%) | 12/12 (100%) | Dead-GELU 坍塌（$s_{\max}=+140.5$） |
| `v3.11b`（$O(1)$ QK-RMSNorm CA） | **30** | **24.56 ms** | **43.71 ms** | **9.74×**（`6.38×` E2E） | 95.6% | 14/25 (56%) | 9/9 (100%) | $s_{\max}=3.47$，$\text{pre\_gelu\_pos}=1.8\%$ |

> **核心工程结论：** 将指针键迁入缓存前缀可将热阶段 1 计算压缩至恒定 `30` tokens（$N=60$ 时阶段 1 提速 **`9.74×`** / 端到端提速 **`6.38×`**，幻觉仍为 `0%`），却在异构 3–4 设备组合指令上触发**笛卡尔积叠加坍塌**（`M2/multi_hetero`：`100% → 36% → 56%`，其中 `100%` 误报均为同房间对角误绑）。凡涉及多目标异构组合绑定，必须保留 $O(N)$ 查询条件化后缀键。

<p align="center">
  <img src="docs/assets/fig5_prefix_key_transition.png" alt="O(N) 后缀键与 O(1) 前缀键相变规律及笛卡尔积叠加机制" width="95%"/>
</p>

### 3. 反事实消融（`A4`）与 Plan-A 防过拟合诊断

| 实验面板 / 变体 | 配置说明 | 总体 E2E (600) | 非升级 (540) | 拒答准确率 | 3-Seed 翻转率 | 核心发现 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **A4 · 完整 PSD（`r2_fixed`）** | `cf=0.25`, `shuffle=On`（GUI 0.3B BF16） | 88.67% | 98.52% | 100.00% | 1.00% | 兼顾校准拒答与目录顺序不变性 |
| **A4 · `a4_cf000_shuffle_on`** | `cf=0.00`, `shuffle=On` | 73.33% | 71.11% | **0.00%** | 2.33% | 移除反事实样本导致拒答完全归零（E2E `-15.34 pp`） |
| **A4 · `a4_cf025_shuffle_off`** | `cf=0.25`, `shuffle=Off` | **95.17%** | **100.00%** | 100.00% | **0.33%** | 固定目录序上限（较打乱提升 `+6.50 pp`） |
| **Plan-A · `PSD W4A16 QAT`** | MCP 0.3B：修复前 `64.00%` → Plan-A | **75.50%** | 81.48% | 97.33% | 11.22% | **`+11.50 pp`**（`epoch_1_mid`、`lr=5e-6`、$T=2.0$、统一 `boundary`） |
| **Plan-A · `AR+GBNF W4A16 QAT`** | MCP 0.3B：修复前 `33.33%` → Plan-A | **65.00%** | 72.22% | 84.00% | 15.06% | **`+31.67 pp`**（PTQ 验证底线阻断 2-epoch QAT 过拟合坍塌） |

> *延期消融透明声明：* 其余 7 组 `0.3B` 消融重跑（`a4_cf000_shuffle_off`、`4× A2`、`2× A3`）因触及单次 A100 24 小时会话上限而延期，本文刻意排除旧版 `top1_top2` 混合数据以保证严格可比性。

<p align="center">
  <img src="docs/assets/fig6_ablations_plana.png" alt="0.3B A4 反事实消融与 Plan-A 防过拟合前后诊断对比" width="95%"/>
</p>

---

<a id="quickstart"></a>
## 快速上手

### 环境安装

```bash
git clone https://github.com/yes999zc/pointer-slot-decoding.git
cd pointer-slot-decoding
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,paper]"
```

### 零 GPU 本地全量验证与资产校验

所有单元测试、静态代码检查、5 门控防泄露/不变量审计、9 份 LaTeX 表格/宏与 7 张矢量图表的字节级核验，以及仓库卫生检查均可在纯 CPU 环境本地运行：

```bash
# 1. 单元与集成测试套件
pytest

# 2. 静态代码风格检查
ruff check src tests scripts

# 3. 5 门控预检（防泄露、STE、语法掩码及官方 BFCL 一致性）
python3 scripts/preflight_experiment_audit.py

# 4. 字节级核验全部 9 份 LaTeX 表格/宏与 7 张矢量 PDF 图表
python3 experiments/scripts/generate_paper_assets.py --verify

# 5. 仓库卫生审计（体积上限、禁用二进制、零隐私/凭据泄露）
python3 scripts/check_repo_hygiene.py
```

---

<a id="repository-structure"></a>
## 仓库结构

```text
pointer-slot-decoding/
├── README.md                                # 英文项目主页
├── README_zh.md                             # 简体中文项目主页（本文件）
├── LICENSE                                  # Apache License 2.0 开源协议
├── CITATION.cff                             # CFF 1.2.0 引用元数据（GitHub & Zenodo DOI）
├── pyproject.toml                           # Python 包与工具链配置
├── configs/
│   ├── ablations/                           # A1-A4 消融实验 YAML 配置
│   ├── official_bfcl/                       # 官方 BFCL v4 实验配置
│   └── scales/                              # 多尺度 MCP 与 GUI 实验配置
├── docs/
│   ├── assets/                              # 7 张高分辨率 GitHub 渲染 PNG 图表
│   ├── METHODOLOGY.md                       # 数学公式与架构设计规范
│   ├── ARXIV_OUTLINE.md                     # 论文大纲与消融矩阵
│   └── MILESTONES.md                        # 阶段路线图
├── experiments/
│   ├── benchmark1_home_control/             # 严格只读匿名化 4-bit MLX & C++ MNN 端侧汇总
│   ├── phase4b_clean/                       # 标准 A100-40GB 4B MCP/GUI 及 0.3B/4B 官方 BFCL v4 结果 JSON
│   ├── phase4b_clean_r2/                    # 标准 A100-40GB 0.3B Plan-A r2_fixed MCP/GUI/A4 结果 JSON
│   └── scripts/generate_paper_assets.py     # 确定性 LaTeX 表格、宏与矢量图生成/核验脚本
├── paper/
│   ├── main.tex                             # 英文 arXiv LaTeX 主稿件（v1.1.0）
│   ├── references.bib                       # 经核验的参考文献库（见 paper/CITATION_AUDIT.md）
│   ├── sections/                            # 模块化论文章节（01-08）
│   ├── tables/                              # 自动生成的 LaTeX 表格与 generated_macros.tex
│   ├── figures/                             # 自动生成的矢量 PDF 图表与原生 TikZ 图 1
│   └── zh/                                  # 中文精读版（LaTeX + Markdown）
├── scripts/
│   ├── check_repo_hygiene.py                # 自动化体积 / 二进制 / 隐私防线脚本
│   ├── preflight_experiment_audit.py        # 5 门控零 GPU 不变量与防泄露预检
│   └── remote_run_*.py                      # 单卡 GPU 训练与评测运行脚本
├── src/ptrslot/
│   ├── core/                                # 因果模式、指针/级联头、槽位解码器、STE/Self-OPD QAT
│   ├── backends/                            # 可选 PyTorch <-> MLX 数值一致性校验
│   ├── benchmarks/                          # MCP、GUI、官方 BFCL v4 AST 评测、只读家居导入器
│   └── eval/                                # 校准（ECE/Brier）、排列翻转率、泄露审计与同步延迟
└── tests/                                   # 单元与端到端自动化测试套件
```

---

<a id="arxiv-status"></a>
## arXiv 投稿状态与背书说明

`v1.1.0` 预印本稿件已完备就绪——包含 Zenodo 永久归档 DOI（[`10.5281/zenodo.25436808`](https://doi.org/10.5281/zenodo.25436808)）、[编译版 PDF](https://github.com/yes999zc/pointer-slot-decoding/releases/download/v1.1.0/Pointer-Slot-Decoding_arXiv_v1.1.0_PubFigs.pdf) 与干净的 `pdflatex` 投稿源码包，正准备提交至 arXiv **`cs.CL` / `cs.LG`** 分类。  
如果您具备 arXiv 对应领域背书资格并认可本项工作的价值，诚挚欢迎联系作者 **CONG ZHANG**（`bakey.zhang@bd-ae.com` · `zhangcong1985@gmail.com`）提供背书支持！

---

<a id="citation"></a>
## 引用信息

如果您的研究或工程工作使用了 Pointer-Slot Decoding (PSD)、基准套件或可验证实验流水线，欢迎引用：

```bibtex
@misc{zhang2026pointer,
  title         = {Pointer-Then-Slot: Bridging Decision Models and Constrained Decoding via Single-KV Causal Execution},
  author        = {Zhang, Cong},
  year          = {2026},
  month         = dec,
  version       = {v1.1.0},
  publisher     = {Zenodo},
  doi           = {10.5281/zenodo.25436808},
  url           = {https://doi.org/10.5281/zenodo.25436808},
  note          = {Concept DOI: 10.5281/zenodo.25436807. Code and verified artifacts: https://github.com/yes999zc/pointer-slot-decoding}
}
```

**作者与联系方式：** CONG ZHANG · 独立研究者（Independent Researcher）· `bakey.zhang@bd-ae.com` · `zhangcong1985@gmail.com`  
机器可读引用元数据同步维护于 [`CITATION.cff`](CITATION.cff)。

---

## 开源协议与隐私边界声明

- **开源协议：** 本项目采用 [Apache License 2.0](LICENSE) 协议开源。
- **隐私与数据边界：** 本仓库包含 **零私有家庭数据集、零真实设备实体 ID、零真实用户原始语料**。[`experiments/benchmark1_home_control/`](experiments/benchmark1_home_control/) 中的基准 #1 智能家居指标均为严格只读的匿名化汇总结果，并由 [`scripts/check_repo_hygiene.py`](scripts/check_repo_hygiene.py) 自动强制校验。[`src/ptrslot/benchmarks/`](src/ptrslot/benchmarks/) 中的合成邮箱与 IP 段均使用标准保留域名 `.example` 与 RFC-1918 合成占位段。

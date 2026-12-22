<div align="center">

# Pointer-Slot Decoding (PSD)

### *面向量化与多工具智能体的单骨干、单 KV 缓存统一结构化执行架构*

**[English](README.md) · [简体中文](README_zh.md)**

<p>
  <a href="https://psd.bakeyzhang.dev"><img src="https://img.shields.io/badge/Project_Page-psd.bakeyzhang.dev-0F766E.svg?logo=githubpages&logoColor=white" alt="项目主页"></a>
  <a href="https://doi.org/10.5281/zenodo.25436807"><img src="https://zenodo.org/badge/github/1503899180.svg" alt="Zenodo DOI"></a>
  <a href="https://github.com/yes999zc/pointer-slot-decoding/releases/download/v1.2.1/paper_en.pdf"><img src="https://img.shields.io/badge/Paper_PDF-v1.2.1-0072B2.svg?logo=adobeacrobatreader&logoColor=white" alt="论文 PDF v1.2.1"></a>
  <a href="#arxiv-status"><img src="https://img.shields.io/badge/arXiv-In_Progress-B31B1B.svg?logo=arxiv&logoColor=white" alt="arXiv 进行中"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-2563EB.svg" alt="Apache-2.0 协议"></a>
</p>

<p>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB.svg?logo=python&logoColor=white" alt="Python 3.11+"></a>
  <a href="#main-results"><img src="https://img.shields.io/badge/Verified_Scales-0.3B_%26_4B-4F46E5.svg" alt="实证规模 0.3B & 4B"></a>
  <a href="#quickstart"><img src="https://img.shields.io/badge/Pytest-128_Passed-16A34A.svg?logo=pytest&logoColor=white" alt="Pytest 128 项通过"></a>
  <a href="https://huggingface.co/Bask2021/pointer-slot-decoding-0.3b-mcp"><img src="https://img.shields.io/badge/Hugging_Face-0.3B_MCP_Live-16A34A.svg?logo=huggingface&logoColor=white" alt="Hugging Face 0.3B MCP 已上线"></a>
  <a href="https://www.modelscope.ai/models/CONG_ZHANG/pointer-slot-decoding-0.3b-mcp"><img src="https://img.shields.io/badge/ModelScope-0.3B_MCP_Live-0F766E.svg" alt="ModelScope 0.3B MCP 已上线"></a>
</p>

**[项目展示页](https://psd.bakeyzhang.dev) · [英文 PDF（`v1.2.1`）](https://github.com/yes999zc/pointer-slot-decoding/releases/download/v1.2.1/paper_en.pdf) · [中文 PDF（`v1.2.1`）](https://github.com/yes999zc/pointer-slot-decoding/releases/download/v1.2.1/paper_zh.pdf) · [Release `v1.2.1`](https://github.com/yes999zc/pointer-slot-decoding/releases/tag/v1.2.1) · [HF 权重](https://huggingface.co/Bask2021/pointer-slot-decoding-0.3b-mcp) · [HF MLX 4-bit](https://huggingface.co/Bask2021/pointer-slot-decoding-0.3b-mcp-mlx-4bit) · [ModelScope](https://www.modelscope.ai/models/CONG_ZHANG/pointer-slot-decoding-0.3b-mcp) · [核心亮点](#why-psd) · [主要结果](#main-results) · [科学边界](#honest-scientific-boundaries) · [快速上手](#quickstart) · [引用信息](#citation)**

<br/>

<img src="docs/assets/psd_how_it_works_zh.png" alt="Pointer-Slot Decoding (PSD) 怎么工作？—— 4 大模块 + 1 份缓存" width="96%"/>

<p><em><strong>一句话看懂：</strong>1 个基础 LLM 只读一遍指令和工具清单，把记忆存进 1 份共用 KV Cache；超轻 2–6 MB FP32 指针与意图外挂头要么 <strong>0 字输出立刻早退</strong>（快 3×），要么原地锁死工具编号、让同一个 LLM 直接复用刚才的记忆填入短 JSON 参数——全程 <strong>0% 编造工具名</strong>。</em></p>

</div>

---

<a id="news"></a>
## 动态与路线图

- **`2026-12-22` · 发布 `v1.2.1` — 顶会定稿论文（42 篇实时核验文献）、Phase 13 全量对照与 Phase 14 纯 MLX 4-Bit 端侧包（[Release `v1.2.1`](https://github.com/yes999zc/pointer-slot-decoding/releases/tag/v1.2.1)）：**
  - **Phase 13 硬化完结（`0` 延期消融）与 `v1.2.1` 文献锚点补全：** 补齐全部 15 组同卡 A100/L4 消融、0.3B MCP 三随机种子方差研究（总体 E2E 持平 `71.78±6.02% vs. 72.00±6.44%`，PSD 非升级领先 `78.95% vs. 75.68%` 且翻转率降 `1.49×`）、同构 Plan-A 4B AR QAT 对照（`95.17%` vs. `97.17%` PSD QAT，翻转降 `3.18×`）、编译级 C++ `xgrammar==0.2.9` 延迟对照（MCP `1.21×` / GUI `2.03×` / 拒答 `3.52×`，Eager A100 拐点 `2.31–2.33` tok）、预算对齐 `0.3B`/`4B` 官方 BFCL v4（`37.61%` / `60.08%`）、零成本阶段 2 序列似然校准（PSD 内部 4B ECE 降 **`7.46×`**，`0.3431 → 0.0460`），并新增 15 篇实时核验的 2023–2026 年 12 月权威锚点引用（`CITATION_AUDIT.md` 共 42 篇）。直接下载 [英文 `v1.2.1` PDF](https://github.com/yes999zc/pointer-slot-decoding/releases/download/v1.2.1/paper_en.pdf)、[中文 `v1.2.1` PDF](https://github.com/yes999zc/pointer-slot-decoding/releases/download/v1.2.1/paper_zh.pdf) 与 [中文精读版（`v1.2.1`）](paper/zh/Pointer-Slot-Decoding_中文精读版_v1.2.md)（`12` 份自动生成表格、`8` 张矢量 PDF 图）。
  - **Phase 14 独立纯 MLX 4-Bit 端侧包正式上线：** 零 PyTorch 真实打包 4-bit MLX 权重包同步上线 **[Hugging Face](https://huggingface.co/Bask2021/pointer-slot-decoding-0.3b-mcp-mlx-4bit)** 与 **[ModelScope](https://www.modelscope.ai/models/CONG_ZHANG/pointer-slot-decoding-0.3b-mcp-mlx-4bit)**（[`mlx_runtime.py`](src/ptrslot/backends/mlx_runtime.py)、[`export_mlx_4bit.py`](scripts/export_mlx_4bit.py)、[`demo_mlx_4bit.py`](examples/demo_mlx_4bit.py)、[`EDGE_MLX_BENCH_REPORT.md`](docs/EDGE_MLX_BENCH_REPORT.md)）——核心包仅 **`169.15 MiB`**（`N=600` 占用 `428.4 MiB` RSS + `1,166.6 MiB` Metal 峰值），PTQ-floor 实测 `68.83%` E2E（工具 ID `80.50%`、拒答 `100.00%`、幻觉 `0.00%`、与 MPS 一致率 `96.88%`），并给出 M2 Ultra 同硬件 4-bit 延迟拐点（约 `~5–6` tokens，双工具并行提速 `1.10×`）。
- **`2026-12-20` · 开源权重正式上线（`0.3B MCP + PSD`，Apache-2.0）与 `v1.1.1` 发布：** 验证版 `MNN-Pocket-0.3B` 权重（`BF16` + `W4A16` + `2.04 MB` FP32 双外部头）同步上线 **[Hugging Face](https://huggingface.co/Bask2021/pointer-slot-decoding-0.3b-mcp)** 与 **[ModelScope](https://www.modelscope.ai/models/CONG_ZHANG/pointer-slot-decoding-0.3b-mcp)**，配套概念 DOI [`10.5281/zenodo.25436807`](https://doi.org/10.5281/zenodo.25436807) 与双语主页 **[psd.bakeyzhang.dev](https://psd.bakeyzhang.dev)**。
- **`进行中` · arXiv 预印本投稿（`cs.CL` / `cs.LG`）：** 干净的 `v1.2` `pdflatex` 投稿源码包已验证通过，诚挚欢迎合格学者背书（[详情](#arxiv-status)）。

---

<a id="why-psd"></a>
## 为什么需要 PSD？核心亮点速览

当前 LLM 智能体的结构化执行长期割裂为两条路线：**仅预填充决策模型**（极快、0 输出 token，但无法输出自由 JSON 参数或重复多工具链）与**自回归语法受限解码**（`AR+GBNF` / Trie — 语法合法，但在小模型上面临严重的近邻前缀混淆、目录排列翻转与 4-bit 量化脆弱性）。**PSD 在单个标准因果骨干与同一份共享 KV 缓存中将二者合二为一：**

| 评估维度 | PSD 核心表现（`v1.2` 实证） | 实证范围 |
| :--- | :--- | :--- |
| **大型近邻工具目录（`K = 32–36`）** | **4B MCP QAT `97.17%`** vs. 同构 Plan-A 4B AR QAT `95.17%`（`+2.00 pp`，`p=0.0712`；**翻转率降 `3.18×`** `2.17% vs. 6.89%`）· **0.3B MCP 3-Seed QAT** 总体 E2E 持平（`71.78±6.02% vs. 72.00±6.44%`），非升级（`78.95% vs. 75.68%`）、工具 ID（`82.67% vs. 77.78%`）、拒答（`98.44% vs. 79.11%`）全面领先且**翻转率降 `1.49×`**（`-33.1%`）· **4B GUI QAT 非升级 `100.00%`**（`540/540`）、翻转 **`0.00%`** | `MNN-Pocket-0.3B` 与 `Qwen3-4B`，`A100-40GB` |
| **编译级 C++ XGrammar 与 0-Token 早退** | 对照编译级 C++ `xgrammar==0.2.9` 实测 MCP **`1.21×`** · GUI **`2.03×`** · 拒答 **`3.52×`**（A100 盈亏平衡 `2.31–2.33` tok）· 对照 Python GBNF 实测 GUI `2.36×–2.58×`、拒答 `3.05×–3.42×` | 同步三切片延迟 + `xgrammar==0.2.9` |
| **零成本阶段 2 似然校准** | 4B BFCL 上 PSD 内部 ECE 压降 **`7.46×`**（`0.3431 → 0.0460`，`Err@0.9 37.24% → 5.63%`，`Cov@≤5% 0.00% → 27.10%`，`seq_prod`）；严苛 `Cov@≤1%` 尾部 `geom_mean` 占优（4B `7.77% > 4.41%`；0.3B `11.00% > 2.83%`） | 零重训阶段 2 对数概率校准 |
| **真实打包 4-Bit 端侧运行** | **独立纯 MLX MCP（`K=32`，零 PyTorch）：** **`169.15 MiB`** 部署包 · `428.4 MiB` RSS + `1,166.6 MiB` Metal 峰值 · `68.83%` PTQ-floor E2E · M2 Ultra 拐点 `~5–6` tok（双工具并行 **`1.10×`**）· **智能家居 MLX `98.33%`**（实体翻转 `0.00%` / E2E 翻转 `2.50%`）· **C++ MNN `99.2%`**（异构 `25/25`） | 真实打包 4-bit Apple MLX 与 C++ MNN CPU |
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

下文全部数值与 [`paper/tables/*.tex`](paper/tables/)（`12` 份自动生成 `.tex` 文件）及 [`paper/tables/generated_macros.tex`](paper/tables/generated_macros.tex) 保持 **100% 字节级一致**（`v1.2_Hardened_03B_4B` 实证范围：Phase 4B + Phase 13 Route A/B + Phase 14 MLX；零 `8B` 行、零提示泄露，全部受限与 PSD 行均为 `0.00%` 幻觉）。

### 核心指标总览（`v1.2` W4A16 QAT 与真实打包 4-Bit 端侧）

| 基准与模型规模 | 硬件 / 量化模式 | `PSD` 总体（非升级） | `AR+GBNF` 总体（非升级） | `PSD` vs. `AR` 差值 | 3-Seed 翻转（`PSD` / `AR`） | 热延迟提速（执行 / 拒答） |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **MCP（`K=32`）· 0.3B（3-Seed）** | A100 · W4A16 QAT†（`{42,43,44}`） | 71.78±6.02%（**`78.95±6.06%`**） | 72.00±6.44%（`75.68±3.34%`） | 总体持平 / 非升级 **`+3.27 pp`** | **10.59%** / 15.84%（**`1.49×`**） | `0.97×` / **`3.05×`**（`s=42`） |
| **MCP（`K=32`）· 4B（Plan-A）** | A100 · W4A16 QAT†（Track 3） | **97.17%**（`96.85%`） | 95.17%§（`94.63%`） | **`+2.00 pp`**（`p=0.0712`）§ | **2.17%** / 6.89%（**`3.18×`**） | **`1.21×`** XGr / **`3.52×`** XGr |
| **GUI（`K=36`）· 0.3B** | A100 · W4A16 QAT† | **88.00%**（`97.78%`） | 81.00%（`90.00%`） | **`+7.00 pp`** | **1.61%** / 2.50% | **`2.58×`** / **`3.25×`** |
| **GUI（`K=36`）· 4B** | A100 · W4A16 QAT† | 95.17%（**`100.00%`**） | **98.50%**‡（`98.33%`） | 非升级 **`+1.67 pp`** | **0.00%** / 1.00% | **`2.03×`** XGr / **`3.52×`** XGr |
| **MCP（`K=32`）· 0.3B 端侧** | **纯 MLX 4-bit（M2 Ultra）** | **68.83%**（PTQ-floor*，ID `80.50%`） | 同硬件 4-bit AR 对照 | 与 MPS 一致 `96.88%` | 拒答 `100.0%` / 幻觉 `0.00%` | 并行 **`1.10×`**（拐点 `~5–6` tok） |
| **智能家居 `eval_120` · 0.3B** | **真实 4-bit MLX** | **98.33%** 修复后（`95.00%` 原始） | — | 实体 **`100.00%`** | **0.00%** 实体（`2.50%` E2E） | **`51.55 ms`**（磁盘 `169.14 MB`） |
| **智能家居 `eval_500` · 0.3B** | **真实 4-bit C++ MNN** | **99.2%**（异构 `25/25`） | — | 幻觉 **`0.00%`** | **0.0%** 同房间误报 | `278.89 ms` @ `N=60` CPU |

> **† 量化来源与编译级语法对照：** CUDA W4A16 行均采用 `simulated_bf16_fake_quant`（group-64 仿射伪量化，`is_real_int4_kernel=False`）。Track 4 在 `Qwen3-4B` 上对照编译级 C++ **`xgrammar==0.2.9`** 给出标准 token 对齐延迟投影：**`1.21×`** MCP、**`2.03×`** GUI、**`3.52×`** 拒答（A100 盈亏平衡 `2.31–2.33` tokens；明确不将未训练基座空对象 `{}` 的 `4.82×` 异常值作为主结论）。真实打包 4-bit 内核（`is_real_int4_kernel=True`）由独立纯 MLX（`169.15 MiB`，零 PyTorch）与 C++ MNN 实测验证。  
> **§ 4B MCP Track 3 同构 Plan-A 对照：** 为 4B `AR+GBNF QAT` 补齐同构 Plan-A 护栏（`epochs_3c=1`、`lr=5e-6`、`T=2.0`、`ptq_valid_floor`）后，其 E2E 从无保底的 `91.00%` 回升至 **`95.17%`**（非升级 `94.63%`，Arg-EM `98.72%`）。对照该公平基线，4B `PSD QAT`（`97.17%`）仍保持 `+2.00 pp` 优势（配对 McNemar `p=0.0712`）、**3-Seed 翻转率低 `3.18×`**（`2.17%` vs. `6.89%`）且拒答 `100.00%` vs. `84.00%`，而 4B AR QAT 在参数 EM 上占优（`98.72%` vs. `95.64%`，`p=0.0095`）。  
> **‡ 非升级切片（`N=540`）与 0.3B 三随机种子说明：** 在 `0.3B` MCP 上，三随机种子 `{42,43,44}` QAT 总体 E2E 统计持平（`71.78±6.02%` vs. `72.00±6.44%`），但 PSD 在非升级（`78.95±6.06% vs. 75.68±3.34%`，`{43,44}` 配对 McNemar `p=0.0005`）、工具 ID（`82.67% vs. 77.78%`）、拒答（`98.44% vs. 79.11%`）全面领先，并将翻转率压降 **`1.49×`**（`-33.1%`，`10.59% vs. 15.84%`）。升至 `4B` 规模后，PSD 彻底消除 0.3B MCP 升级坍塌（`100.00%`），并在 4B GUI 非升级切片取得 **`100.00%`（`540/540`）** 与 **`0.00%`** 翻转率。  
> **\* Phase 14 纯 MLX 端侧包：** `169.15 MiB`（`162.60 MiB` 打包 `uint32` 骨干 + `1.95 MiB` FP32 外部头 + `4.60 MiB` 分词器/元数据），全量 `N=600` 占用 `428.4 MiB` RSS + `1,166.6 MiB` Metal 峰值（Demo 仅 `402.9 MiB` RSS + `415.7 MiB` Metal），源自 HF 0.3B MCP `PTQ-floor` 权重（同硬件 M2 Ultra 对照：拒答 `30.46 ms AR vs. 39.49 ms PSD [0.77×]`、单工具 `94.99 ms AR vs. 96.84 ms 对齐 / 84.96 ms 实测 PSD [0.98×/1.12×]`、双工具并行 `243.48 ms AR vs. 221.54 ms PSD [1.10×]`）。

<p align="center">
  <img src="docs/assets/fig2_cross_domain_03b_4b.png" alt="0.3B 至 4B 跨领域精度-延迟帕累托前沿" width="95%"/>
</p>
<p align="center"><em><strong>图 2 — 跨领域精度-延迟帕累托前沿（0.3B → 4B，A100-40GB）：</strong> 含 Track 3 同构 Plan-A 4B AR QAT 对照（<code>95.17%</code> 星标）与 0.3B seed=42 轨迹（3-Seed 总体 E2E 持平，PSD 非升级与稳定性占优）。</em></p>

<p align="center">
  <img src="docs/assets/fig7_v12_calibration_and_breakeven.png" alt="v1.2 阶段 2 似然校准与编译级 C++ XGrammar 及 M2 Ultra 4-Bit MLX 延迟拐点" width="95%"/>
</p>
<p align="center"><em><strong>图 7（<code>v1.2</code> 新增）— 阶段 2 校准与编译级 C++ XGrammar / 真实 4-Bit MLX 延迟拐点：</strong> 左图：零成本接入阶段 2 <code>seq_prod</code> 将 PSD 内部 4B BFCL ECE 降低 <code>7.46×</code>（<code>0.3431 → 0.0460</code>）、<code>Cov@≤5%</code> 从 <code>0.00%</code> 升至 <code>27.10%</code>，而 <code>geom_mean</code> 守住严格 <code>Cov@≤1%</code> 尾部（<code>7.77% &gt; 4.41%</code>）。右图：编译级 C++ <code>xgrammar==0.2.9</code> 实测提速（MCP <code>1.21×</code> / GUI <code>2.03×</code> / 拒答 <code>3.52×</code>；拐点 <code>2.31–2.33</code> tok）与真实 4-bit M2 Ultra MLX 对照（拐点 <code>~5–6</code> tok，并行 <code>1.10×</code>）。</em></p>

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
| | `AR+GBNF (W4A16 QAT 无保底†)` | 91.00% | 90.00% | 7.78% | 0.0124 | 1454.7 | 239.3 |
| | `AR+GBNF (W4A16 QAT Plan-A†, Track 3)` | 95.17% | 94.63% | 6.89% | 0.0119 | 1445.6 | 235.5 |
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

> *\*`v3.8_clean` 透明标注：* 因安全拒答话术子切片（`85.0%` 精确措辞、`0` 提示注入穿透）及严格 `0.5%` 商用高置信度错误闸门（`0.6% > 0.5%`）如实标记为 `all_redlines_passed=false`。Round 3 `PSD 4-bit Self-OPD QAT` 在匿名真实家庭测试集上同样达到 `100.0%`。

</details>

---

<a id="honest-scientific-boundaries"></a>
## 坦诚的科学边界与机制诊断

我们坚持将负结果、能力边界与修复前诊断回归同台公开，拒绝选择性汇报：

| 边界 / 负结果 | 核心实测现象 | 根因定位与工程建议 |
| :--- | :--- | :--- |
| **1. 官方 BFCL v4（`N=476`）与校准** | 预算对齐使 `0.3B` PSD QAT 升至 **`37.61%`**（与标准 5-ep AR `37.18%` 及 B-3a 8-ep AR QAT `38.66%` 统计持平，配对 McNemar `p=0.6353`；4-bit 零掉点）、`4B` PSD QAT 升至 **`60.08%`**，但 4B 仍较标准 4-ep AR（`64.92%`/`65.55%`）差 **`-4.84 / -5.47 pp`**（同测 6-ep AR 过拟合至 `61.76%`/`59.87%`）。零成本阶段 2 `seq_prod` 将 PSD 内部 4B ECE 压降 **`7.46×`**（`0.3431 → 0.0460`）。 | 小目录（`K=2–4`）深嵌套 JSON 中指针消歧收益有限。全局 ECE 与 `Cov@≤5%`（`0% → 27.10%`）选 `seq_prod`，严苛 `Cov@≤1%` 尾部选 `geom_mean`（4B `7.77% > 4.41%`；0.3B `11.00% > 2.83%`）。全量与 `bfcl-eval==2026.3.23` 达成 `100.00%` 一致。 |
| **2. `O(N)` 后缀键 vs. `O(1)` 前缀键与端侧拐点** | 将指针键迁入缓存前缀可将热阶段 1 压缩至恒定 `30` tokens（`N=60` 提速 `9.74×` S1 / `6.38×` E2E），却导致多目标异构绑定崩溃（`M2/multi_hetero`: `100% → 36% → 56%`）。在真实 4-bit M2 Ultra MLX 上，PSD 拐点为节省 `~5–6` tokens（并行 `1.10×`），对应 A100 C++ XGrammar 下 `2.31–2.33` tokens。 | **单查询笛卡尔积叠加坍塌** + `Dead-GELU`（`100%` 误报均为同房间对角误绑）。凡涉及多目标异构组合绑定，必须保留 `O(N)` 查询条件化后缀键。 |
| **3. 全量同卡消融（`0` 延期）与 0.3B 方差** | 全部 15 组 A100/L4 消融已悉数完结。去掉反事实样本（`cf=0`）使 GUI 拒答跌至 `0.00%`（`-15.34 pp`），QAT 阶段冻结阶段 1 头部（`a3_freeze_stage1`）跨卡稳定掉点（A100 `65.67%` QAT vs. 完整 QAT `75.50%`，`-9.83 pp` 触发 PTQ 保底回退；L4 `69.17%` QAT / `64.67%` PTQ vs. `70.67%` BF16）。 | 单种子 0.3B E2E 方差达 `±7.56 pp`，因此单种子 `margin`/`RMSNorm`/`KL` E2E 差值不宜过度解读（A100 上 `a3_no_kl_anchor` QAT 非升级 `80.19%` 仍略低于完整版 `81.48%`）。 |
| **4. `0.3B` 模板训练范围 vs. 开放口语输入（`BFCL v3 live` 分布外诊断）** | 已开源的 `0.3B` MCP 权重仅在 `2,400` 条合成**英文**模板样本上训练（每划分 `3` 套固定 `server + op + k=v` 模板；零中文、零自然口语语料、扁平基础参数）。在公开数据集 **`BFCL v3 live`** 的零重训分布外检查中（`n=2,190`、`mean K=2.93`，`TEST` 划分 `n=1,122`），默认门执行覆盖率跌至 **`0.6%`**，单分数 `AUROC` 降至 **`0.32–0.54`**（`0.317–0.539`），验证集拟合重标定亦无法挽救（`p_exec@FPR≤5%`：覆盖率 `3.7%` / 错误风险 `51.2%`；`AURC 0.57–0.62` vs. 全接受 `0.61`），尽管绕过门禁的指针 Top-1 仍有 **`66.3%`**（随机基线 `42.1%`）。 | **不要把 `0.3B` 模板参考权重当作零样本通用助手开箱即用。** 分布外输入会使阶段 1 `NONE`/拒答门饱和，仅靠推理期调阈值无法救回。`0.3B` 落地必须依赖封闭/垂直域的**专项训练数据**（如基准 #1 智能家居：`eval_120`/`eval_500` 在**纯文本**真实 4-bit MLX 下达 `98.33%` / `98.4%`，并非依赖 ASR 语义改写），推荐按 PSD 内置方案做 **LoRA（`r=32, alpha=64`，覆盖 `q/k/v/o/gate/up/down`）+ 未冻结 FP32 阶段 1 双头（`2.04 MB`）** 联合微调（阶段 3C QAT 同样不要冻结阶段 1 头部；仅训头只适合快速探针）。高危操作、路径与权限等硬安全规则必须交由**外部策略层**拦截。 |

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
| | `AR+GBNF (8-ep BF16 / QAT, B-3a)` | **39.50%** / 38.66% | 100.00% / 100.00% | 78.57% / 77.31% | 27.66% / 25.91% | — | — |
| | `PSD (对齐 5-ep BF16 / QAT, Track 2)` | 37.61% / 37.61% | 100.00% / 100.00% | 88.24% / 90.55% | 35.99% / 31.86% | — | — |
| **4B** | `AR+GBNF (标准 4-ep BF16)` | 64.92% | 96.67% | 95.59% | 15.41% | 1463.4 | 233.2 |
| | `AR+GBNF (标准 4-ep W4A16 PTQ†)` | **65.55%** | 98.33% | 96.22% | 15.34% | 1518.7 | 232.8 |
| | `AR+GBNF (标准 4-ep W4A16 QAT†)` | 57.56% | 100.00% | 89.50% | 15.27% | 1459.1 | 235.8 |
| | `Pointer-Only (BF16)` | 12.39% | 98.33% | 95.59% | 2.45% | 70.0 | 67.8 |
| | `PSD (标准 2-ep BF16)` | 57.98% | 98.33% | 95.59% | 20.17% | 1426.9 | 68.5 |
| | `PSD (标准 2-ep W4A16 PTQ†)` | 56.09% | 98.33% | 95.80% | 21.22% | 1489.1 | 69.4 |
| | `PSD (标准 2-ep W4A16 QAT†)` | 58.61% (`+2.52 pp` vs. PTQ) | 100.00% | 95.80% | 17.02% | 1417.0 | **68.9** (`3.42×`) |
| | `AR+GBNF (6-ep BF16 / QAT, B-3b)` | 61.76% / 59.87% | 100.00% / 100.00% | 92.02% / 91.39% | 16.04% / 18.00% | — | — |
| | `PSD (对齐 4-ep BF16 / QAT, B-3b)` | 59.24% / **60.08%** | 100.00% / 100.00% | **97.69%** / **96.43%** | 18.14% / 16.53% | — | — |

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
| **PSD-0.3B-MCP 纯 MLX 4-Bit** *（Apache-2.0）* | 打包 `uint32` `MNN-Pocket-0.3B`（`162.60 MiB`） | **`1.95 MiB`** FP32（总包 `169.15 MiB`） | 多服务器 MCP（`K=32`，零 PyTorch） | `68.83%` PTQ-floor E2E · `80.50%` 工具 ID · `100.00%` 拒答 · `428.4 MiB` RSS + `1,166.6 MiB` Metal 峰值（`N=600`） | [Hugging Face](https://huggingface.co/Bask2021/pointer-slot-decoding-0.3b-mcp-mlx-4bit) · [魔搭 ModelScope](https://www.modelscope.ai/models/CONG_ZHANG/pointer-slot-decoding-0.3b-mcp-mlx-4bit) · [`demo_mlx_4bit.py`](examples/demo_mlx_4bit.py) |

> **适用范围与使用提示（下载前必看）：** **PSD 是一种领域无关的方法论；下方开源的 `0.3B` MCP 权重只是英文模板基准下的参考权重，并非开箱即用的中/英文通用口语路由器。** 其训练仅使用 `2,400` 条合成英文 `server + op + k=v` 模板样本（不含中文、不含自然口语语料、仅扁平基础参数）。未经垂直域重训直接输入开放口语时，阶段 1 拒答门会饱和（公开 `BFCL v3 live` 上默认执行覆盖率仅 `0.6%`、单分数 AUROC `0.32–0.54`，仅靠调阈值无法救回）。实际部署 `0.3B` 时，请使用目标封闭/垂直域专项数据配合 **LoRA（`r=32, alpha=64`，`q/k/v/o/gate/up/down`）+ 未冻结 FP32 阶段 1 双头（`2.04 MB`）** 进行训练（阶段 3A/3B；若继续跑阶段 3C QAT 也务必保持头部解冻，仅训头只适合快速探针，不适合跨语言或口语迁移），并将破坏性操作、路径与权限等硬安全规则放在外部策略层。 详见 [科学边界 #4](#honest-scientific-boundaries)。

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

# 运行 K=32 工具调用 + 0-token 反事实拒答实测脚本（PyTorch）
python3 examples/demo_mcp_03b.py --model-dir ./psd-0.3b-mcp --variant bf16

# 或导出并运行独立纯 MLX 真实打包 4-bit 端侧包（169.15 MiB，零 PyTorch，Apple Silicon）
python3 scripts/export_mlx_4bit.py --src-dir ./psd-0.3b-mcp --out-dir ./psd-0.3b-mcp-mlx4
python3 examples/demo_mlx_4bit.py --bundle-dir ./psd-0.3b-mcp-mlx4
```

### 3. 零 GPU 全量本地验证与论文资产校验

所有单元测试、代码检查、5 门控防泄露预检、字节级 LaTeX 表格/图表核验及仓库卫生防线均可纯 CPU 运行：

```bash
env -u PYTHONPATH pytest                                                     # 128 项通过（非 MLX 环境跳过 3 项）
env -u PYTHONPATH ruff check src tests scripts experiments/scripts examples  # 静态代码检查
env -u PYTHONPATH python3 scripts/preflight_experiment_audit.py              # 5 门控防泄露、STE、语法与 BFCL 一致性校验
env -u PYTHONPATH python3 experiments/scripts/generate_paper_assets.py --verify  # 字节级核验 12 份表格与 8 张矢量图
env -u PYTHONPATH python3 scripts/check_repo_hygiene.py                      # 体积、禁用二进制与零隐私泄露审计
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
│   ├── assets/                              # 10 张高分辨率 PNG 图表（8 张论文图 + 2 张中英原理图）
│   ├── EDGE_MLX_BENCH_REPORT.md             # Phase 14 纯 MLX 4-bit 端侧实测报告
│   ├── METHODOLOGY.md                       # 完整数学公式与架构设计规范
│   └── ARXIV_OUTLINE.md / MILESTONES.md     # 论文大纲与阶段路线图
├── examples/
│   ├── demo_mcp_03b.py                      # 本地 K=32 MCP 推理示例脚本（CUDA / Apple MPS / CPU）
│   └── demo_mlx_4bit.py                     # 独立纯 MLX 4-bit 端侧示例（零 PyTorch 依赖）
├── experiments/
│   ├── benchmark1_home_control/             # 严格只读匿名化 4-bit MLX 与 C++ MNN 端侧汇总
│   ├── phase4b_clean/                       # 标准 A100 4B MCP/GUI 及 0.3B/4B 官方 BFCL v4 结果 JSON
│   ├── phase4b_clean_r2/                    # 标准 A100 0.3B Plan-A r2_fixed MCP/GUI/A4 结果 JSON
│   ├── phase13_v12/                         # Phase 13 Route A/B 硬化消融、3-Seed、XGrammar 与 BFCL JSON
│   ├── phase14_mlx/                         # Phase 14 M2 Ultra 纯 MLX 4-bit AR vs. PSD 延迟 JSON
│   └── scripts/generate_paper_assets.py     # 确定性 LaTeX 表格（12）、宏与矢量图（8）生成脚本
├── paper/                                   # main.tex、sections/01-08、tables/、figures/、zh/
├── scripts/                                 # check_repo_hygiene.py、preflight_experiment_audit.py、远端脚本
├── src/ptrslot/                             # core/、backends/、benchmarks/、eval/
└── tests/                                   # 单元与端到端自动化测试套件
```

</details>

---

<a id="arxiv-status"></a>
## arXiv 投稿状态与背书说明

`v1.2.1` 硬化版预印本已正式发布——包含 Zenodo 永久概念 DOI（[`10.5281/zenodo.25436807`](https://doi.org/10.5281/zenodo.25436807)）、[英文 `v1.2.1` PDF](https://github.com/yes999zc/pointer-slot-decoding/releases/download/v1.2.1/paper_en.pdf)、[中文 `v1.2.1` PDF](https://github.com/yes999zc/pointer-slot-decoding/releases/download/v1.2.1/paper_zh.pdf)、[Release `v1.2.1` 归档](https://github.com/yes999zc/pointer-slot-decoding/releases/tag/v1.2.1)、已上线 `0.3B` 开源权重（[Hugging Face](https://huggingface.co/Bask2021/pointer-slot-decoding-0.3b-mcp) · [ModelScope](https://www.modelscope.ai/models/CONG_ZHANG/pointer-slot-decoding-0.3b-mcp)）与独立纯 MLX 4-bit 端侧包（[Hugging Face](https://huggingface.co/Bask2021/pointer-slot-decoding-0.3b-mcp-mlx-4bit) · [ModelScope](https://www.modelscope.ai/models/CONG_ZHANG/pointer-slot-decoding-0.3b-mcp-mlx-4bit)），正准备提交至 arXiv **`cs.CL` / `cs.LG`** 分类。  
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
  version       = {v1.2.1},
  publisher     = {Zenodo},
  doi           = {10.5281/zenodo.25436807},
  url           = {https://doi.org/10.5281/zenodo.25436807},
  note          = {Concept DOI (resolves to latest version; v1.1.0 DOI: 10.5281/zenodo.25436808). Code: https://github.com/yes999zc/pointer-slot-decoding | Open 0.3B Weights: https://huggingface.co/Bask2021/pointer-slot-decoding-0.3b-mcp}
}
```

- **作者：** CONG ZHANG · 独立研究者（Independent Researcher）· `bakey.zhang@bd-ae.com` · `zhangcong1985@gmail.com` · [`CITATION.cff`](CITATION.cff)
- **开源协议：** [Apache License 2.0](LICENSE)
- **隐私与数据边界：** 本仓库包含零私有家庭数据集、零真实实体 ID、零真实用户语料，由 [`scripts/check_repo_hygiene.py`](scripts/check_repo_hygiene.py) 自动强制校验。所有合成基准邮箱与 IP 段均使用 `.example` 保留域名与 RFC-1918 合成占位段。

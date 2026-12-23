<div align="center">

# Pointer-Slot Decoding (PSD)

### *面向量化与多工具智能体的单骨干、单 KV 缓存统一结构化执行架构*

**[English](README.md) · [简体中文](README_zh.md)**

<p>
  <a href="https://psd.bakeyzhang.dev"><img src="https://img.shields.io/badge/Project_Page-psd.bakeyzhang.dev-0F766E.svg?logo=githubpages&logoColor=white" alt="项目主页"></a>
  <a href="https://doi.org/10.5281/zenodo.25436807"><img src="https://zenodo.org/badge/github/1503899180.svg" alt="Zenodo DOI"></a>
  <a href="https://github.com/yes999zc/pointer-slot-decoding/releases/download/v1.2.3/paper_en.pdf"><img src="https://img.shields.io/badge/Paper_PDF-v1.2.3-0072B2.svg?logo=adobeacrobatreader&logoColor=white" alt="论文 PDF v1.2.3"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-2563EB.svg" alt="Apache-2.0 协议"></a>
</p>

<p>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB.svg?logo=python&logoColor=white" alt="Python 3.11+"></a>
  <a href="#main-results"><img src="https://img.shields.io/badge/Verified_Scales-0.3B_%26_4B-4F46E5.svg" alt="实证规模 0.3B & 4B"></a>
  <a href="#quickstart"><img src="https://img.shields.io/badge/Pytest-132_Passed-16A34A.svg?logo=pytest&logoColor=white" alt="Pytest 132 项通过"></a>
  <a href="https://huggingface.co/Bask2021/pointer-slot-decoding-0.3b-mcp"><img src="https://img.shields.io/badge/Hugging_Face-0.3B_MCP_Live-16A34A.svg?logo=huggingface&logoColor=white" alt="Hugging Face 0.3B MCP 已上线"></a>
  <a href="https://www.modelscope.ai/models/CONG_ZHANG/pointer-slot-decoding-0.3b-mcp"><img src="https://img.shields.io/badge/ModelScope-0.3B_MCP_Live-0F766E.svg" alt="ModelScope 0.3B MCP 已上线"></a>
</p>

**[项目展示页](https://psd.bakeyzhang.dev) · [英文 PDF（`v1.2.3`）](https://github.com/yes999zc/pointer-slot-decoding/releases/download/v1.2.3/paper_en.pdf) · [中文 PDF（`v1.2.3`）](https://github.com/yes999zc/pointer-slot-decoding/releases/download/v1.2.3/paper_zh.pdf) · [Release `v1.2.3`](https://github.com/yes999zc/pointer-slot-decoding/releases/tag/v1.2.3) · [HF 权重](https://huggingface.co/Bask2021/pointer-slot-decoding-0.3b-mcp) · [HF MLX 4-bit](https://huggingface.co/Bask2021/pointer-slot-decoding-0.3b-mcp-mlx-4bit) · [ModelScope](https://www.modelscope.ai/models/CONG_ZHANG/pointer-slot-decoding-0.3b-mcp) · [核心亮点](#why-psd) · [主要结果](#main-results) · [适用范围与局限](#scope-and-limitations) · [快速上手](#quickstart) · [引用信息](#citation)**

<br/>

<img src="docs/assets/psd_how_it_works_zh.png" alt="Pointer-Slot Decoding (PSD) 工作流程：4 大模块 + 1 份缓存" width="96%"/>

<p><em><strong>简要说明：</strong>1 个基础 LLM 只读一遍指令和工具清单，把上下文存入 1 份共用 KV 缓存；2–6 MB 的 FP32 指针与路由外挂头要么以 0 输出词元直接早退（快 3×），要么原地固定工具槽位，让同一个 LLM 直接复用刚才的缓存填入简短 JSON 参数，目录外工具名幻觉为 0%。</em></p>

</div>

---

<a id="news"></a>
## 动态与版本记录

- **`2026-12-23` · 发布 `v1.2.3`（[Release `v1.2.3`](https://github.com/yes999zc/pointer-slot-decoding/releases/tag/v1.2.3)）：** 统一 `CascadeGateMLP` 伪代码与图 1 的未校准指针概率输入及显式 $c_{\text{S1}}$ 公式，新增由 `generate_paper_assets.py` 自动生成并经 `--verify` 校验的 7 张中文实验表（`paper/zh/tables/`，`paper_zh.pdf` 全文 11 张表全部中文化），补齐 `examples/demo_mlx_4bit.py` 的完整 `PointerSelectionPolicy` 逻辑（`132` 项测试通过），恢复官方 Apache-2.0 标准 `LICENSE` 文本，并修正附录图表浮动排版与统计脚注表述。所有实验数值未做任何改动。下载 [英文 `v1.2.3` PDF](https://github.com/yes999zc/pointer-slot-decoding/releases/download/v1.2.3/paper_en.pdf)、[中文 `v1.2.3` PDF](https://github.com/yes999zc/pointer-slot-decoding/releases/download/v1.2.3/paper_zh.pdf) 与 [中文精读版（`v1.2.3`）](paper/zh/Pointer-Slot-Decoding_中文精读版_v1.2.3.md)。
- **`2026-12-22` · 发布 `v1.2.1`（[Release `v1.2.1`](https://github.com/yes999zc/pointer-slot-decoding/releases/tag/v1.2.1)）：**
  - 完成 15 组同卡 A100/L4 消融、0.3B MCP 三随机种子方差研究（总体端到端宏均值相当 `71.78±6.02% vs. 72.00±6.44%`，PSD 非升级宏均值更高 `78.95% vs. 75.68%` 且翻转率低 `1.49×`）、保底保护 4B AR QAT 对照（`95.17%` 对 `97.17%` PSD QAT，`p=0.0712`；翻转率低 `3.18×`）、编译型 C++ `xgrammar==0.2.9` 延迟对照（MCP `1.21×` / GUI `2.03×` / 拒答 `3.52×`，Eager A100 平衡点 `2.31–2.33` 词元）、预算对齐 `0.3B`/`4B` 官方 BFCL v4（`37.61%` / `60.08%`）、无需重训的阶段 2 序列似然校准（PSD 内部 4B ECE 降低 `7.46×`，`0.3431 → 0.0460`）以及 40 篇核验参考文献（`11` 张生成表格、`1` 份数值宏文件与 `8` 幅矢量 PDF 图）。
  - 独立纯 MLX 打包 4-bit 端侧权重包上线 [Hugging Face](https://huggingface.co/Bask2021/pointer-slot-decoding-0.3b-mcp-mlx-4bit) 与 [ModelScope](https://www.modelscope.ai/models/CONG_ZHANG/pointer-slot-decoding-0.3b-mcp-mlx-4bit)（[`mlx_runtime.py`](src/ptrslot/backends/mlx_runtime.py)、[`export_mlx_4bit.py`](scripts/export_mlx_4bit.py)、[`demo_mlx_4bit.py`](examples/demo_mlx_4bit.py)、[`EDGE_MLX_BENCH_REPORT.md`](docs/EDGE_MLX_BENCH_REPORT.md)）：核心包 `169.15 MiB`（`N=600` 占用 `428.4 MiB` RSS + `1,166.6 MiB` Metal 峰值），PTQ 保底权重端到端 `68.83%`（工具标识 `80.50%`、拒答 `100.00%`、目录外幻觉 `0.00%`、与 MPS 一致率 `96.88%`），M2 Ultra 同硬件 4-bit 延迟平衡点约为 `5–6` 个节省词元（双工具并行快 `1.10×`）。
- **`2026-12-20` · 开源权重上线（`0.3B MCP + PSD`，Apache-2.0）与 `v1.1.1` 发布：** `MNN-Pocket-0.3B` 参考权重（`BF16` + `W4A16` + `2.04 MB` FP32 外部双头）上线 [Hugging Face](https://huggingface.co/Bask2021/pointer-slot-decoding-0.3b-mcp) 与 [ModelScope](https://www.modelscope.ai/models/CONG_ZHANG/pointer-slot-decoding-0.3b-mcp)，配套永久概念 DOI [`10.5281/zenodo.25436807`](https://doi.org/10.5281/zenodo.25436807) 与双语项目页 [psd.bakeyzhang.dev](https://psd.bakeyzhang.dev)。

---

<a id="why-psd"></a>
## 为什么需要 PSD？核心特点速览

当前 LLM 智能体的结构化执行主要分为两条路线：仅预填充决策模型（速度快、无输出词元，但无法生成自由 JSON 参数或重复多工具调用链）与自回归语法受限解码（`AR+GBNF` / Trie，可保证语法合法，但在小模型上存在近邻前缀混淆、目录排列翻转与 4-bit 量化退化）。PSD 在单个标准因果骨干与同一份共享 KV 缓存中结合了这两阶段：

| 评估维度 | PSD 主要结果（`v1.2.3`） | 评测范围 |
| :--- | :--- | :--- |
| **近邻工具与控件目录（`K = 32–36`）** | 4B MCP QAT `97.17%` 对比保底保护 4B AR QAT `95.17%`（`+2.00 pp`，`p=0.0712`；翻转率低 `3.18×`，`2.17% vs. 6.89%`）· 0.3B MCP 三随机种子 QAT 总体宏均值相当（`71.78±6.02% vs. 72.00±6.44%`；`{43,44}` 配对 McNemar 上 AR 占优 `p=0.0005`），非升级宏均值（`78.95% vs. 75.68%`）、工具标识（`82.67% vs. 77.78%`）、拒答（`98.44% vs. 79.11%`）更高且翻转率低 `1.49×` · 4B GUI QAT 非升级 `100.00%`（`540/540`）、翻转 `0.00%` | `MNN-Pocket-0.3B` 与 `Qwen3-4B`，`A100-40GB` |
| **编译型 C++ XGrammar 与零词元早退** | 对照编译型 C++ `xgrammar==0.2.9`：MCP `1.21×` · GUI `2.03×` · 拒答 `3.52×`（A100 平衡点 `2.31–2.33` 个节省词元）· 对照 Python GBNF：GUI `2.36×–2.58×`、拒答 `3.05×–3.42×` | 同步三切片延迟 + `xgrammar==0.2.9` |
| **无需重训的阶段 2 似然校准** | 4B BFCL 上 PSD 内部 ECE 降低 `7.46×`（`0.3431 → 0.0460`，`Err@0.9 37.24% → 5.63%`，`Cov@≤5% 0.00% → 27.10%`，`seq_prod`）；严格 `Cov@≤1%` 尾部 `geom_mean` 更优（4B `7.77% > 4.41%`；0.3B `11.00% > 2.83%`） | 阶段 2 受限对数概率联合校准 |
| **打包 4-Bit 端侧运行** | 独立纯 MLX MCP（`K=32`，无 PyTorch）：`169.15 MiB` 部署包 · `428.4 MiB` RSS + `1,166.6 MiB` Metal 峰值 · `68.83%` PTQ 保底端到端 · M2 Ultra 平衡点约 `5–6` 词元（双工具并行 `1.10×`）· 智能家居 MLX `98.33%`（实体翻转 `0.00%` / 端到端翻转 `2.50%`）· C++ MNN `99.2%`（异构 `25/25`） | 打包 4-bit Apple MLX 与 C++ MNN CPU |
| **越界约束与额外开销** | 全行 `0.00%` 目录外幻觉（构造性约束：指针只能从给定目录中选择，不等同于不会选错目录内工具的安全性保证）· 无自定义二维掩码 · 无词表扩展 · FP32 外部头轻量（`0.3B` 为 `2.04 MB`；`4B` 为 `5.90 MB` / `0.0367%`） | 全部 4 个基准领域（`0.3B` 与 `4B`） |

<details>
<summary><strong>实证诊断：无约束 4-Bit AR 与动态 Trie 掩码在小模型上的误差特征（图 3）</strong></summary>

<br/>

<p align="center">
  <img src="docs/assets/fig_diagnosis.png" alt="实证诊断：量化不对称性与动态 Trie 近邻前缀混淆" width="92%"/>
</p>

在基准 #1（`eval_120`，打包 4-bit Apple MLX）上，4-bit PTQ 使无约束 `0.3B` AR 的实体幻觉增至 3 倍（`3.33% → 10.00%`），三随机种子翻转率升至 `45.0%`，而双线性指针头保持 `96.7%`（`0.0%` 幻觉）。加入 Trie 掩码可消除目录外幻觉，但在 `Qwen3-0.6B` 的残余设备控制错误中，仍有 `84.6%`（`11/13`）属于同域近邻兄弟混淆。

</details>

---

<a id="architecture"></a>
## 方法架构

<p align="center">
  <img src="docs/assets/fig1_architecture.png" alt="指针-槽位解码（PSD）单骨干、单 KV 缓存统一架构" width="96%"/>
</p>

PSD 直接运行在标准因果解码器（`MNN-Pocket-0.3B`、`Qwen3-4B`）之上，无需自定义二维注意力掩码，也不扩展词表（复用词表已有的保留控制词元，并对不可信输入执行确定性转义）：

| 阶段 | 核心机制 | 运行时特性 |
| :--- | :--- | :--- |
| **阶段 1A · 可缓存目录前缀 + 带标签哨兵** | 复用目录前缀 KV（`STATE + #0..#(K-1)`），追加转义查询与带标签选项哨兵（`<\|box_start\|>#i id label<\|box_end\|>`），由轻量 FP32 单位 RMSNorm 指针头计算 `NONE` + `K` 个候选的未校准概率 `p_j^raw`。 | 热前缀直接复用；FP32 外部头为 `2.04 MB`（`0.3B`）/ `5.90 MB`（`4B`） |
| **阶段 1B · 多槽位边界间隔门（`Δ_bnd`）** | 按 `entity_first` 因果顺序，紧凑 FP32 级联 MLP 读取 `RMS(h_rt)`、未校准指针概率 `p_j^raw`、激活槽位数（`p_j^raw >= τ`）及 `Δ_bnd = min(H) - max(M)`，随后统一施加验证集温度 `(T_ptr, T_rt, T_act)` 决策 `exec` / `abstain` / `escalate`。 | `abstain` / `escalate` 时以 `0` 个解码词元早退（快 `3.05×–3.42×`） |
| **阶段 2 · 单 KV 固定槽位受限解码** | 无需重新预填充直接复用阶段 1 KV 缓存，由执行器固定所选槽位标识（单次 `#05={...}`、并行多工具或重复数组 `#05=[{...},{...}]`），仅解码简短的语法受限 JSON 参数。 | `0.00%` 目录外工具名幻觉；GUI 阶段 2 词元数减少约 4 倍 |

训练过程结合 `25%` 等长候选删减反事实样本、动态目录打乱、阶段 3B 指针 KL 锚定联合微调，以及阶段 3C 未冻结 FP32 阶段 1 头部的 W4A16 STE 反向 KL Self-OPD QAT。完整数学定义见 [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md)。

---

<a id="main-results"></a>
## 主要结果

全部数值与 [`paper/tables/*.tex`](paper/tables/)（`11` 张自动生成英文表与 `1` 份数值宏文件）、[`paper/zh/tables/*.tex`](paper/zh/tables/)（`7` 张自动生成中文表）及 [`paper/tables/generated_macros.tex`](paper/tables/generated_macros.tex) 完全一致（`generate_paper_assets.py --verify` 校验通过；所有受限与 PSD 行的目录外幻觉率均为 `0.00%`）。

### 核心指标总览（`v1.2.3` W4A16 QAT 与打包 4-Bit 端侧）

| 基准与模型规模 | 硬件 / 量化模式 | `PSD` 总体（非升级） | `AR+GBNF` 总体（非升级） | `PSD` 对比 `AR` | 三种子翻转（`PSD` / `AR`） | 热延迟加速（执行 / 拒答） |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **MCP（`K=32`）· 0.3B（三种子）** | A100 · W4A16 QAT†（`{42,43,44}`） | 71.78±6.02%（**78.95±6.06%**） | 72.00±6.44%（`75.68±3.34%`） | 宏均值持平‡ / 非升级 **`+3.27 pp`** | **10.59%** / 15.84%（`1.49×`） | `0.97×` / **`3.05×`**（`s=42`） |
| **MCP（`K=32`）· 4B（保底保护）** | A100 · W4A16 QAT† | **97.17%**（`96.85%`） | 95.17%§（`94.63%`） | `+2.00 pp`（`p=0.0712`）§ | **2.17%** / 6.89%（`3.18×`） | **`1.21×`** XGr / **`3.52×`** XGr |
| **GUI（`K=36`）· 0.3B** | A100 · W4A16 QAT† | **88.00%**（`97.78%`） | 81.00%（`90.00%`） | **`+7.00 pp`** | **1.61%** / 2.50% | **`2.58×`** / **`3.25×`** |
| **GUI（`K=36`）· 4B** | A100 · W4A16 QAT† | 95.17%（**100.00%**） | **98.50%**‡（`98.33%`） | 非升级 **`+1.67 pp`** | **0.00%** / 1.00% | **`2.03×`** XGr / **`3.52×`** XGr |
| **MCP（`K=32`）· 0.3B 端侧** | 纯 MLX 4-bit（M2 Ultra） | **68.83%**（PTQ 保底*，标识 `80.50%`） | 同硬件 4-bit AR 对照 | 与 MPS 一致 `96.88%` | 拒答 `100.0%` / 幻觉 `0.00%` | 并行 **`1.10×`**（平衡点 `~5–6` 词元） |
| **智能家居 `eval_120` · 0.3B** | 打包 4-bit MLX | **98.33%** 修复后（`95.00%` 原始） | -- | 实体 **100.00%** | **0.00%** 实体（`2.50%` 端到端） | **51.55 ms**（磁盘 `169.14 MB`） |
| **智能家居 `eval_500` · 0.3B** | 打包 4-bit C++ MNN | **99.2%**（异构 `25/25`） | -- | 幻觉 **0.00%** | **0.0%** 同房间误报 | `278.89 ms` @ `N=60` CPU |

> **† 量化来源与编译型语法对照：** CUDA W4A16 行均采用 `simulated_bf16_fake_quant`（BF16 计算下的 group-64 仿射伪量化，`is_real_int4_kernel=False`）。编译型语法对照在 `Qwen3-4B` 上基于 C++ `xgrammar==0.2.9` 给出词元数匹配的延迟映射：`1.21×` MCP、`2.03×` GUI、`3.52×` 拒答（A100 盈亏平衡点为 `2.31–2.33` 个节省词元，已排除未微调基座提前闭合空 `{}` 的伪影）。真实打包 4-bit 核（`is_real_int4_kernel=True`）在独立纯 MLX（`169.15 MiB`，无 PyTorch）与 C++ MNN 上实测验证。  
> **§ 4B MCP 保底保护对照：** 为 4B `AR+GBNF QAT` 施加保底保护设置（`epochs_3c=1`、`lr=5e-6`、`T=2.0`、`ptq_valid_floor`）后，其端到端准确率从无保底的 `91.00%` 提升至 `95.17%`（非升级 `94.63%`，参数精确匹配 `98.72%`）。对照该基线，4B `PSD QAT`（`97.17%`）在总体端到端上高 `+2.00 pp`（配对 McNemar `p=0.0712`，在 `α=0.05` 下不显著），在三种子翻转率（低 `3.18×`，`2.17%` 对 `6.89%`）、工具标识（`98.33%` 对 `95.83%`，`p=0.0101`）与拒答率（`100.00%` 对 `84.00%`，`p<1e-6`）上占优；4B AR QAT 在自由参数精确匹配上更优（`98.72%` 对 `95.64%`，`p=0.0095`）。基准 #2 按服务名互斥划分但工具族模板同构，跨 schema 互斥泛化由官方 BFCL v4 评测。  
> **‡ 非升级切片（`N=540`）与 0.3B 三随机种子 McNemar 说明：** 在 `0.3B` MCP 的三随机种子 `{42,43,44}` 上，总体端到端宏均值为 `71.78±6.02%`（PSD）对 `72.00±6.44%`（AR+GBNF）。在对种子 `{43,44}` 合并（`N=1,200`）的配对 McNemar 检验中，受 0.3B 合成 `escalate` 波动影响，`AR+GBNF` 在总体端到端上占优（`75.50%` 对 `69.92%`，`b10=149, b01=216, p=0.0005`），而在 `{43,44}` 非升级子集上两者为 `77.69%`（PSD）对 `77.41%`（AR+GBNF）（`p=0.9073`）。跨全部三个随机种子，PSD 的非升级宏均值（`78.95±6.06%` 对 `75.68±3.34%`）、工具标识（`82.67%` 对 `77.78%`）、拒答率（`98.44%` 对 `79.11%`）更高，且排列翻转率低 `1.49×`（`10.59%` 对 `15.84%`）。升至 `4B` 规模后，0.3B 在 MCP 上的升级退化消失（`100.00%`），4B GUI 非升级切片达到 `100.00%`（`540/540`）与 `0.00%` 翻转率。  
> **\* 纯 MLX 4-Bit 端侧包：** `169.15 MiB`（`162.60 MiB` 打包 `uint32` 骨干 + `1.95 MiB` FP32 外部头 + `4.60 MiB` 分词器与元数据），全量 `N=600` 占用 `428.4 MiB` RSS + `1,166.6 MiB` Metal 峰值（示例脚本占用 `402.9 MiB` RSS + `415.7 MiB` Metal），导出自 HF 0.3B MCP 的 PTQ 保底权重（同硬件 M2 Ultra 对照：拒答 `30.46 ms AR vs. 39.49 ms PSD [0.77×]`、自然分布 `94.99 ms AR vs. 96.84 ms 匹配 / 84.96 ms 实测 PSD [0.98×/1.12×]`、双工具并行 `243.48 ms AR vs. 221.54 ms PSD [1.10×]`）。

<p align="center">
  <img src="docs/assets/fig2_cross_domain_03b_4b.png" alt="0.3B 至 4B 跨领域精度-延迟帕累托轨迹" width="95%"/>
</p>
<p align="center"><em><strong>图 2：跨领域精度-延迟帕累托轨迹（0.3B → 4B，A100-40GB）。</strong> 含同构保底保护 4B AR QAT 对照（<code>95.17%</code> 星标）与 0.3B seed=42 轨迹（三随机种子总体宏均值持平，PSD 在非升级宏均值与翻转稳定性上更优）。</em></p>

<p align="center">
  <img src="docs/assets/fig7_calibration_and_breakeven.png" alt="阶段 2 似然校准与编译型 C++ XGrammar 及 M2 Ultra 4-Bit MLX 延迟平衡点" width="95%"/>
</p>
<p align="center"><em><strong>图 6：阶段 2 校准与编译型 C++ XGrammar / 打包 4-Bit MLX 延迟平衡点。</strong> 左图：无需重训接入阶段 2 <code>seq_prod</code> 将 PSD 内部 4B BFCL ECE 降低 <code>7.46×</code>（<code>0.3431 → 0.0460</code>）、<code>Cov@≤5%</code> 从 <code>0.00%</code> 升至 <code>27.10%</code>，而 <code>geom_mean</code> 在严格 <code>Cov@≤1%</code> 尾部更优（<code>7.77% &gt; 4.41%</code>）。右图：编译型 C++ <code>xgrammar==0.2.9</code> 加速（MCP <code>1.21×</code> / GUI <code>2.03×</code> / 拒答 <code>3.52×</code>；平衡点 <code>2.31–2.33</code> 词元）与 4-bit M2 Ultra MLX 对照（平衡点 <code>~5–6</code> 词元，并行 <code>1.10×</code>）。</em></p>

<details>
<summary><strong>展开完整 29 行 A100-40GB 跨领域主表（BF16 / W4A16 PTQ / W4A16 QAT / Pointer-Only）</strong></summary>

<br/>

全参数 W4A16 QAT 预算对齐（`MNN-Pocket-0.3B` 保底保护 QAT 协议；`Qwen3-4B` `bf16_sr_full`）与 `torch.cuda.synchronize()` 同步三切片延迟：

| 基准与模型规模 | 范式与精度 | 总体端到端 (600) | 非升级 (540) | 三种子翻转率 | 折外 ECE | 热执行 p50 (ms) | 热拒答 p50 (ms) |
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
| | `AR+GBNF (W4A16 QAT 保底保护†)` | 95.17% | 94.63% | 6.89% | 0.0119 | 1445.6 | 235.5 |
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
<summary><strong>展开同步三切片热延迟拆解（图 4）</strong></summary>

<br/>

<p align="center">
  <img src="docs/assets/fig3_latency_3slice.png" alt="A100-40GB 同步三切片热延迟对比" width="95%"/>
</p>

隔离 `exec_matched_catalog` 与 `abstain_early_exit` 后，PSD 在 GUI 上取得 `2.36×–2.58×` 热执行加速（阶段 2 词元数减少约 4 倍：`4B` 为 `2.97` 对 `11.88`；`0.3B` 为 `3.19` 对 `12.66`），并在全部六个任务与规模组合上取得 `3.05×–3.42×` 零词元拒答早退加速。

</details>

<details>
<summary><strong>展开打包 4-Bit Apple MLX 端侧完整表（已定稿 <code>eval_120</code> 与临时版 17 工具测试集）</strong></summary>

<br/>

基于 `MNN-Pocket-0.3B`（`2.04 MB` FP32 外部头，打包 4-bit `real_int4_mlx`，`is_real_int4_kernel=True`）的只读匿名端侧汇总指标：

| 评测快照 | 运行时变体（真实 MLX） | 原始端到端 | 修复后端到端 | 实体 / M1 | 幻觉率 | 三种子翻转率 | 折外 ECE | 磁盘占用 | 峰值 RSS | 热 p50 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **已定稿 `eval_120`** *（10 工具）* | `PSD BF16` | 91.67% | 95.00% | 96.67% | 0.00% | 4.17% | 0.0379 | 584.13 MB | 824.92 MB | 61.93 ms |
| | `PSD 4-bit PTQ` | 90.83% | 94.17% | 95.83% | 0.00% | 6.67% | 0.0480 | 169.14 MB | 397.84 MB | 52.62 ms |
| | `PSD 4-bit Self-OPD QAT` | **95.00%** | **98.33%** | **100.00%** | 0.00% | **0.00%** | **0.0183** | 169.14 MB | 395.69 MB | **51.55 ms** |
| **临时 17 工具 `eval_500`*** *（17 工具）* | `PSD BF16` | -- | 97.8% | 98.75% | 0.00% | 0.0% | 0.0114 | 584.14 MB | 851.14 MB | 62.29 ms |
| | `PSD 4-bit PTQ` | -- | 96.6% | 96.25% | 0.00% | 0.0% | 0.0117 | 169.15 MB | 400.05 MB | 47.29 ms |
| | `PSD 4-bit QAT + Policy` | -- | **98.4%** | **98.75%** | 0.00% | **0.0%** | **0.0054** | 169.15 MB | **382.22 MB** | **50.53 ms** |

> *\*子表 B 说明：* 临时版 17 工具测试集有两项内部发布阈值未达标：安全拒答话术精确措辞率为 `85.0%`（`0` 次提示注入穿透），高置信度错误率为 `0.6%`（限值为 `0.5%`）。在 `eval_120` 中，`PSD 4-bit Self-OPD QAT` 在 40 例匿名真实家庭测试上达到 `100.0%`。

</details>

---

<a id="scope-and-limitations"></a>
## 适用范围、局限与机制诊断

我们将负面结果、能力边界与无保底 QAT 过拟合诊断一并列出：

| 边界 / 负面结果 | 实测现象 | 原因分析与工程建议 |
| :--- | :--- | :--- |
| **1. 官方 BFCL v4（`N=476`）与校准** | 预算对齐使 `0.3B` PSD QAT 升至 `37.61%`（与 5 轮 AR `37.18%` 及 8 轮对照 AR QAT `38.66%` 统计持平，配对 McNemar `p=0.6353`；4-bit 零掉点）、`4B` PSD QAT 升至 `60.08%`，但 4B 仍较 4 轮基线 AR（`64.92%`/`65.55%`）低 `-4.84 / -5.47 pp`（6 轮 AR 则过拟合至 `61.76%`/`59.87%`）。无需重训的阶段 2 `seq_prod` 将 PSD 内部 4B ECE 降低 `7.46×`（`0.3431 → 0.0460`）。 | 小目录（`K=2–4`）嵌套 JSON 中指针消歧的额外空间有限。整体 ECE 与 `Cov@≤5%`（`0% → 27.10%`）选用 `seq_prod`，严格 `Cov@≤1%` 尾部选用 `geom_mean`（4B `7.77% > 4.41%`；0.3B `11.00% > 2.83%`）。全量与 `bfcl-eval==2026.3.23` 保持 `100.00%` 一致。 |
| **2. `O(N)` 后缀键对比 `O(1)` 前缀键与端侧平衡点** | 将指针键移入缓存前缀可将热阶段 1 降至固定 `30` 词元（`N=60` 加速 `9.74×` S1 / `6.38×` E2E），但导致多目标异构绑定退化（`M2/multi_hetero`: `100% → 36% → 56%`）。在 4-bit M2 Ultra MLX 上，PSD 盈亏平衡点约为 `5–6` 个节省词元（并行 `1.10×`），对应 A100 C++ XGrammar 下 `2.31–2.33` 个词元。 | 单查询笛卡尔积交叉激活与未归一化 `Dead-GELU`（残余误报 `100%` 为同房间对角误绑）。涉及多目标异构组合绑定时应保留 `O(N)` 查询条件化后缀键。 |
| **3. 全量同卡消融与 0.3B 方差** | 在 15 组 A100/L4 消融中，去掉反事实样本（`cf=0`）使 GUI 拒答降至 `0.00%`（`-15.34 pp`），QAT 阶段冻结阶段 1 头部（`a3_freeze_stage1`）在两张显卡上均稳定下降（A100 `65.67%` QAT 对完整 QAT `75.50%`，`-9.83 pp`；L4 `69.17%` QAT 对 `70.67%` BF16）。 | 单种子 0.3B 端到端标准差达 `±7.56 pp`，因此单种子的 `margin`/`RMSNorm`/`KL` 差值不能单独视为单调增益（A100 上 `a3_no_kl_anchor` QAT 非升级 `80.19%` 低于完整版 `81.48%`）。 |
| **4. `0.3B` 模板训练范围与开放口语输入（`BFCL v3 live` 分布外诊断）** | 已开源的 `0.3B` MCP 权重仅在 `2,400` 条合成英文模板样本上训练（每划分 `3` 套固定 `server + op + k=v` 模板；无中文、无自然口语语料、仅扁平基础参数）。在公开数据集 `BFCL v3 live` 的零重训分布外检查中（`n=2,190`、`mean K=2.93`，`TEST` 划分 `n=1,122`），默认门执行覆盖率降至 `0.6%`，单分数 `AUROC` 降至 `0.32–0.54`，验证集重标定亦无法恢复（`p_exec@FPR≤5%`：覆盖率 `3.7%` / 错误风险 `51.2%`），尽管不经门禁的指针 Top-1 仍有 `66.3%`（随机基线 `42.1%`）。 | 请勿将 `0.3B` 模板参考权重直接当作零样本通用口语助手使用。分布外输入会使阶段 1 `NONE`/拒答门饱和，仅靠推理期调整阈值无法恢复。实际 `0.3B` 垂直场景落地需使用目标领域语料（如基准 #1 智能家居在纯文本 4-bit MLX 下达到 `98.33%` / `98.4%`），按内置方案对 LoRA（`r=32, alpha=64`，覆盖 `q/k/v/o/gate/up/down`）与未冻结 FP32 阶段 1 双头（`2.04 MB`）做联合微调（阶段 3C QAT 同样保持头部未冻结），并将高危动作、路径与权限边界交由外部策略层控制。 |

<details>
<summary><strong>1. 展开官方 BFCL v4 完整表与图 5（<code>N_test=476</code>，100.00% 官方一致性）</strong></summary>

<br/>

无 `bfcl_category=` 提示泄露，`schema_disjoint` 划分（`1,177` 训练 / `240` 验证 / `476` 测试），理论 AST 上限 `99.89%`，`0/1,893` 分歧：

| 规模 | 范式与精度 | AST 准确率 | 无关拒答 | 阶段 1 原始标识 | 三种子翻转率 | 热执行 p50 (ms) | 热拒答 p50 (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.3B** | `AR+GBNF (BF16)` | **37.18%** | 100.00% | 77.52% | 28.29% | 1154.7 | 182.6 |
| | `AR+GBNF (W4A16 PTQ†)` | 37.18% | 98.33% | 80.46% | 31.02% | 1051.6 | 181.5 |
| | `AR+GBNF (W4A16 QAT†)` | 35.71% | 100.00% | 77.10% | 27.38% | 1161.8 | 182.9 |
| | `Pointer-Only (BF16)` | 12.61% | 100.00% | 88.24% | 7.42% | 58.0 | 53.5 |
| | `PSD (BF16)` | 29.83% | 100.00% | 88.24% | 38.66% | 848.6 | 53.9 |
| | `PSD (W4A16 PTQ†)` | 23.53% | 100.00% | 86.55% | 41.39% | 756.0 | 55.3 |
| | `PSD (W4A16 QAT†)` | 34.87% (`+11.34 pp` vs. PTQ) | 100.00% | **91.18%** | 36.48% | 961.7 | **55.5** (`3.30×`) |
| | `AR+GBNF (8 轮同轮数对照 BF16 / QAT)` | **39.50%** / 38.66% | 100.00% / 100.00% | 78.57% / 77.31% | 27.66% / 25.91% | -- | -- |
| | `PSD (阶段 2 对齐 5 轮 BF16 / QAT)` | 37.61% / 37.61% | 100.00% / 100.00% | 88.24% / 90.55% | 35.99% / 31.86% | -- | -- |
| **4B** | `AR+GBNF (基线 4 轮 BF16)` | 64.92% | 96.67% | 95.59% | 15.41% | 1463.4 | 233.2 |
| | `AR+GBNF (基线 4 轮 W4A16 PTQ†)` | **65.55%** | 98.33% | 96.22% | 15.34% | 1518.7 | 232.8 |
| | `AR+GBNF (基线 4 轮 W4A16 QAT†)` | 57.56% | 100.00% | 89.50% | 15.27% | 1459.1 | 235.8 |
| | `Pointer-Only (BF16)` | 12.39% | 98.33% | 95.59% | 2.45% | 70.0 | 67.8 |
| | `PSD (基线 2 轮 BF16)` | 57.98% | 98.33% | 95.59% | 20.17% | 1426.9 | 68.5 |
| | `PSD (基线 2 轮 W4A16 PTQ†)` | 56.09% | 98.33% | 95.80% | 21.22% | 1489.1 | 69.4 |
| | `PSD (基线 2 轮 W4A16 QAT†)` | 58.61% (`+2.52 pp` vs. PTQ) | 100.00% | 95.80% | 17.02% | 1417.0 | **68.9** (`3.42×`) |
| | `AR+GBNF (同轮数 6 轮 BF16 / QAT)` | 61.76% / 59.87% | 100.00% / 100.00% | 92.02% / 91.39% | 16.04% / 18.00% | -- | -- |
| | `PSD (阶段 2 对齐 4 轮 BF16 / QAT)` | 59.24% / **60.08%** | 100.00% / 100.00% | **97.69%** / **96.43%** | 18.14% / 16.53% | -- | -- |

<p align="center">
  <img src="docs/assets/fig4_official_bfcl.png" alt="官方 BFCL v4 精度轨迹与子集拆解" width="95%"/>
</p>

</details>

<details>
<summary><strong>2. 展开 <code>O(N)</code> 与 <code>O(1)</code> 前缀键对比完整表与图 7（打包 4-Bit C++ MNN）</strong></summary>

<br/>

打包 4-bit C++ MNN（`MNN-Pocket-0.3B`，Apple Silicon CPU，`--threads 8 --warm-prefix`，`N=60` 活跃实体）：

| 架构变体（4-bit C++ MNN） | 前向词元（`N=60`） | 阶段 1 p50（`N=60`） | 端到端 p50（`N=60`） | 阶段 1 加速比 | `eval_500` | `M2/multi_hetero` | 同房间误报 | 诊断探针 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `O(N)` 后缀键（基线） | 334 | 239.18 ms | 278.89 ms | 1.00× | **99.2%** | **25/25 (100%)** | 0% | 查询条件化键 `h_k` |
| `O(1)` 前缀双线性 | **30** | 24.91 ms | 44.94 ms | 9.60× | 94.6% | 9/25 (36%) | 100% | 单查询笛卡尔积叠加 |
| `O(1)` 前缀交叉注意力（未归一） | **30** | 25.62 ms | 44.94 ms | 9.34× | 95.8% | 14/25 (56%) | 12/12 (100%) | Dead-GELU 死区（`s_max = +140.5`） |
| `O(1)` 前缀交叉注意力（QK-RMSNorm） | **30** | **24.56 ms** | **43.71 ms** | **9.74×**（`6.38×` E2E） | 95.6% | 14/25 (56%) | 9/9 (100%) | `s_max = 3.47`，`pre_gelu_pos = 1.8%` |

<p align="center">
  <img src="docs/assets/fig5_prefix_key_transition.png" alt="O(N) 后缀键与 O(1) 前缀键延迟与多设备精度对比" width="95%"/>
</p>

</details>

<details>
<summary><strong>3. 展开反事实消融（<code>A4</code>）与保底保护防过拟合完整表与图 8</strong></summary>

<br/>

| 实验子表 / 变体 | 配置说明 | 总体端到端 (600) | 非升级 (540) | 拒答准确率 | 三种子翻转率 | 主要结论 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **A4 · 完整 PSD** | `cf=0.25`, `shuffle=On`（GUI 0.3B BF16） | 88.67% | 98.52% | 100.00% | 1.00% | 兼顾校准拒答与目录顺序不变性 |
| **A4 · `a4_cf000_shuffle_on`** | `cf=0.00`, `shuffle=On` | 73.33% | 71.11% | **0.00%** | 2.33% | 移除反事实样本使拒答降至 0%（端到端 `-15.34 pp`） |
| **A4 · `a4_cf025_shuffle_off`** | `cf=0.25`, `shuffle=Off` | **95.17%** | **100.00%** | 100.00% | **0.33%** | 预随机化目录不重排上限（较每轮重排高 `+6.50 pp`） |
| **保底保护 · `PSD W4A16 QAT`** | MCP 0.3B：无保底 `64.00%` → 保底保护 | **75.50%** | 81.48% | 97.33% | 11.22% | `+11.50 pp`（`epoch_1_mid`、`lr=5e-6`、`T=2.0`、统一 `boundary`） |
| **保底保护 · `AR+GBNF W4A16 QAT`** | MCP 0.3B：无保底 `33.33%` → 保底保护 | **65.00%** | 72.22% | 84.00% | 15.06% | `+31.67 pp`（PTQ 验证集下限阻止 2 轮 QAT 过拟合） |

<p align="center">
  <img src="docs/assets/fig6_ablations_stabilized.png" alt="0.3B 反事实与打乱消融及无保底与保底保护 QAT 对比" width="95%"/>
</p>

</details>

---

<a id="model-zoo"></a>
## 开源权重一览（Model Zoo）

所有模型权重文件托管于 Hugging Face 与魔搭 ModelScope（不存入 Git 仓库），配套可运行推理示例位于 [`examples/`](examples/)：

| 开源模型 | 底座模型 | 外部 FP32 头 | 适用基准（`K=32`） | L4 / M2 Ultra 实测指标（`N=600`） | 下载与示例 |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **PSD-0.3B-MCP** *（Apache-2.0）* | `taobao-mnn/MNN-Pocket-0.3B`（`361.6M`） | `2.04 MB`（`509,984` 参数） | 多服务器 MCP（`bfcl_mcp`） | BF16 `74.67%` 端到端 / W4A16† `70.00%` · `0.00%` 幻觉 · `100.00%` 拒答（Mac MPS `105–126 ms`、`0` 词元早退） | [Hugging Face](https://huggingface.co/Bask2021/pointer-slot-decoding-0.3b-mcp) · [魔搭 ModelScope](https://www.modelscope.ai/models/CONG_ZHANG/pointer-slot-decoding-0.3b-mcp) · [`demo_mcp_03b.py`](examples/demo_mcp_03b.py) |
| **PSD-0.3B-MCP 纯 MLX 4-Bit** *（Apache-2.0）* | 打包 `uint32` `MNN-Pocket-0.3B`（`162.60 MiB`） | `1.95 MiB` FP32（总包 `169.15 MiB`） | 多服务器 MCP（`K=32`，无 PyTorch） | `68.83%` PTQ 保底端到端 · `80.50%` 工具标识 · `100.00%` 拒答 · `428.4 MiB` RSS + `1,166.6 MiB` Metal 峰值（`N=600`） | [Hugging Face](https://huggingface.co/Bask2021/pointer-slot-decoding-0.3b-mcp-mlx-4bit) · [魔搭 ModelScope](https://www.modelscope.ai/models/CONG_ZHANG/pointer-slot-decoding-0.3b-mcp-mlx-4bit) · [`demo_mlx_4bit.py`](examples/demo_mlx_4bit.py) |

> **适用范围与使用提示（下载前请先阅读）：** PSD 是一种领域无关的方法论；上方开源的 `0.3B` MCP 权重只是英文模板基准下的参考权重，并非开箱即用的中文或英文通用口语路由器。该权重仅使用 `2,400` 条合成英文 `server + op + k=v` 模板样本训练（不含中文、不含自然口语语料、仅扁平基础参数）。未经领域微调直接输入开放口语时，阶段 1 拒答门会出现饱和（公开 `BFCL v3 live` 上默认执行覆盖率仅 `0.6%`、单分数 AUROC 为 `0.32–0.54`，仅靠调阈值无法恢复）。实际垂直部署 `0.3B` 时，请使用目标领域专项数据配合 LoRA（`r=32, alpha=64`，`q/k/v/o/gate/up/down`）+ 未冻结 FP32 阶段 1 双头（`2.04 MB`）进行训练（阶段 3A/3B；若继续运行阶段 3C QAT 同样保持头部未冻结，仅训头只适合快速探针），并将破坏性操作、路径与权限边界放在外部策略层。详见 [适用范围与局限 #4](#scope-and-limitations)。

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

### 2. 本地运行开源 `0.3B` 权重（支持 CUDA / Apple MPS / CPU）

```bash
# 从 Hugging Face 下载（或使用魔搭镜像）
huggingface-cli download Bask2021/pointer-slot-decoding-0.3b-mcp --local-dir ./psd-0.3b-mcp
# 魔搭 ModelScope 镜像：
# modelscope download --model CONG_ZHANG/pointer-slot-decoding-0.3b-mcp --local_dir ./psd-0.3b-mcp

# 运行 K=32 工具调用 + 零词元反事实拒答示例脚本（PyTorch）
python3 examples/demo_mcp_03b.py --model-dir ./psd-0.3b-mcp --variant bf16

# 或导出并运行独立纯 MLX 打包 4-bit 端侧包（169.15 MiB，无 PyTorch，Apple Silicon）
python3 scripts/export_mlx_4bit.py --src-dir ./psd-0.3b-mcp --out-dir ./psd-0.3b-mcp-mlx4
python3 examples/demo_mlx_4bit.py --model-dir ./psd-0.3b-mcp-mlx4
```

### 3. 纯 CPU 本地验证与论文图表校验

全部单元测试、静态代码检查、5 项提示泄露与量化/语法契约预检、LaTeX 中英文表格和矢量图核验及仓库卫生检查均可在纯 CPU 下运行：

```bash
env -u PYTHONPATH pytest                                                     # 132 项通过（无 MLX 环境时自动跳过 MLX 测试）
env -u PYTHONPATH ruff check src tests scripts experiments/scripts examples  # 静态代码检查
env -u PYTHONPATH python3 scripts/preflight_experiment_audit.py              # 5 项防泄露、STE、语法与 BFCL 一致性预检
env -u PYTHONPATH python3 experiments/scripts/generate_paper_assets.py --verify  # 校验 11 张英文表 + 1 份数值宏 + 7 张中文表 + 8 幅矢量图
env -u PYTHONPATH python3 scripts/check_repo_hygiene.py                      # 文件体积、二进制与隐私边界检查
```

<details>
<summary><strong>展开仓库目录结构</strong></summary>

```text
pointer-slot-decoding/
├── README.md / README_zh.md                 # 中英文双语项目说明
├── LICENSE / CITATION.cff / pyproject.toml  # Apache-2.0 协议、CFF 1.2.0 元数据与包配置
├── configs/                                 # scales/、official_bfcl/、ablations/ (A1-A4)
├── docs/
│   ├── CNAME                                # 自定义域名配置（psd.bakeyzhang.dev）
│   ├── index.html                           # 双语 GitHub Pages 项目主页源码
│   ├── assets/                              # 10 张高分辨率 PNG 图表（8 张论文图 + 2 张中英概览图）
│   ├── EDGE_MLX_BENCH_REPORT.md             # 纯 MLX 4-bit 端侧实测报告
│   ├── EDGE_FORMATS_REPORT.md               # 端侧部署格式可行性分析
│   └── METHODOLOGY.md                       # 数学公式与架构设计规范
├── examples/
│   ├── demo_mcp_03b.py                      # 本地 K=32 MCP 推理示例脚本（CUDA / Apple MPS / CPU）
│   └── demo_mlx_4bit.py                     # 独立纯 MLX 4-bit 端侧示例（无 PyTorch 依赖）
├── experiments/
│   ├── benchmark1_home_control/             # 只读匿名化 4-bit MLX 与 C++ MNN 端侧汇总
│   ├── phase4b_clean/                       # A100 4B MCP/GUI 及 0.3B/4B 官方 BFCL v4 结果 JSON
│   ├── phase4b_clean_r2/                    # A100 0.3B 保底保护 MCP/GUI/A4 结果 JSON
│   ├── phase13_v12/                         # 同卡消融、三随机种子、XGrammar 与 BFCL JSON
│   ├── phase14_mlx/                         # M2 Ultra 纯 MLX 4-bit AR 对比 PSD 延迟 JSON
│   └── scripts/generate_paper_assets.py     # LaTeX 表格（11 英文 + 7 中文）、宏（1）与矢量图（8）生成脚本
├── paper/                                   # main.tex、sections/01-08、tables/、figures/、zh/
├── scripts/                                 # check_repo_hygiene.py、preflight_experiment_audit.py、训练评测脚本
├── src/ptrslot/                             # core/、backends/、benchmarks/、eval/
└── tests/                                   # 132 项单元与端到端自动化测试套件
```

</details>

---

<a id="citation"></a>
## 引用信息与开源协议

```bibtex
@misc{zhang2026pointer,
  title         = {Pointer-Then-Slot: Bridging Decision Models and Constrained Decoding via Single-KV Causal Execution},
  author        = {Zhang, Cong},
  year          = {2026},
  month         = dec,
  version       = {v1.2.3},
  publisher     = {Zenodo},
  doi           = {10.5281/zenodo.25436807},
  url           = {https://doi.org/10.5281/zenodo.25436807},
  note          = {Concept DOI (resolves to latest version; v1.1.0 DOI: 10.5281/zenodo.25436808). Code: https://github.com/yes999zc/pointer-slot-decoding | Open 0.3B Weights: https://huggingface.co/Bask2021/pointer-slot-decoding-0.3b-mcp}
}
```

- **作者：** CONG ZHANG · 独立研究者（Independent Researcher）· `bakey.zhang@bd-ae.com` · `zhangcong1985@gmail.com` · [`CITATION.cff`](CITATION.cff)
- **开源协议：** [Apache License 2.0](LICENSE)
- **隐私与数据边界：** 本仓库不包含私有家庭数据集、真实实体标识或原始用户语料，由 [`scripts/check_repo_hygiene.py`](scripts/check_repo_hygiene.py) 自动校验。所有合成基准邮箱与 IP 地址均使用 `.example` 保留域名与 RFC-1918 合成占位网段。

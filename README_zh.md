<div align="center">

# Pointer-Slot Decoding (PSD)

### *开源工程技术报告：单 KV 工具路由、语法约束参数解码与端侧 4-Bit 打包推理实践与复盘*

**[English](README.md) · [简体中文](README_zh.md)**

<p>
  <a href="https://psd.bakeyzhang.dev"><img src="https://img.shields.io/badge/项目主页-psd.bakeyzhang.dev-0F766E.svg?logo=githubpages&logoColor=white" alt="项目主页"></a>
  <a href="https://doi.org/10.5281/zenodo.25436807"><img src="https://zenodo.org/badge/github/1503899180.svg" alt="Zenodo DOI"></a>
  <a href="https://github.com/yes999zc/pointer-slot-decoding/releases/download/v1.3.1/tech_report_zh.pdf"><img src="https://img.shields.io/badge/中文技术报告_PDF-v1.3.1-0072B2.svg?logo=adobeacrobatreader&logoColor=white" alt="中文技术报告 PDF v1.3.1"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-2563EB.svg" alt="Apache-2.0 License"></a>
</p>

<p>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB.svg?logo=python&logoColor=white" alt="Python 3.11+"></a>
  <a href="#mlx-edge-runtime"><img src="https://img.shields.io/badge/纯_MLX_4--Bit-169.15_MiB-0F766E.svg" alt="纯 MLX 4-Bit 169.15 MiB"></a>
  <a href="#quickstart"><img src="https://img.shields.io/badge/Pytest-143_通过-16A34A.svg?logo=pytest&logoColor=white" alt="Pytest 143 通过"></a>
  <a href="https://huggingface.co/Bask2021/pointer-slot-decoding-0.3b-mcp-mlx-4bit"><img src="https://img.shields.io/badge/HF_MLX_4--Bit-已发布-16A34A.svg?logo=huggingface&logoColor=white" alt="HF MLX 4-Bit"></a>
  <a href="https://www.modelscope.ai/models/CONG_ZHANG/pointer-slot-decoding-0.3b-mcp"><img src="https://img.shields.io/badge/ModelScope-原型权重-0F766E.svg" alt="ModelScope 原型权重"></a>
</p>

**[项目主页](https://psd.bakeyzhang.dev) · [英文技术报告 (`v1.3.1`)](https://github.com/yes999zc/pointer-slot-decoding/releases/download/v1.3.1/tech_report_en.pdf) · [中文技术报告 (`v1.3.1`)](https://github.com/yes999zc/pointer-slot-decoding/releases/download/v1.3.1/tech_report_zh.pdf) · [Release `v1.3.1`](https://github.com/yes999zc/pointer-slot-decoding/releases/tag/v1.3.1) · [历史归档 `v1.2.4`](https://github.com/yes999zc/pointer-slot-decoding/releases/tag/v1.2.4) · [MLX 4-Bit 实测](#mlx-edge-runtime) · [BFCL v4 踩坑复盘](#bfcl-postmortem) · [选型建议](#decision-guide) · [快速上手](#quickstart)**

<br/>

<img src="docs/assets/psd_how_it_works_zh.png" alt="Pointer-Slot Decoding (PSD) 工作流程：4 大模块与 1 份缓存" width="96%"/>

</div>

> **项目定位声明（`v1.3.1` 工程技术报告）：**
> 本仓库定位为**开源工程原型与技术复盘报告（Engineering Technical Report & Postmortem）**，不再作为学术论文、理论创新或 SOTA 榜单宣称。PSD 在同一份共享 KV 缓存中组合了三项已有工程机制（隐状态路由探针 + 双线性指针选槽 + 前缀固定受限解码）。**旧版 `v1.2.4` 撤回说明：** 早期 `v1.2.4` 报告的 `97.17%`（合成 MCP）与 `60.08%`（5 子集 BFCL）等结论因事后审计查出捷径已正式撤出主结论并降级归档（见第 5 节与报告附录）。从 `v1.3` 起本仓库聚焦四块真实硬干货：
> 1. 完整的单 KV 开源实现与零 PyTorch 依赖的打包 4-bit Apple MLX 端侧运行时（核心包 `169.15 MiB`）；
> 2. 同硬件 Apple M2 Ultra 真实 4-bit 带宽实测（揭示真实 `~5–6` 词元盈亏平衡点）；
> 3. 基于官方 8 子集 BFCL v4 数据（自定义工具互斥切分，不可与官方榜单直接对比）的洁净复验踩坑复盘；
> 4. 坦诚披露并降级归档早期 `v1.2.x` 合成 MCP / GUI / 5 子集 BFCL 缺陷。

---

<a id="news"></a>
## 版本更新

- **`2026-12-27` · Release `v1.3.1`（口径与命名勘误补丁）：** 明确标注 BFCL v4 洁净实验采用自定义工具互斥切分（不可直接对标官方榜单）；将日志负值 `valid_nll_score` 修正为正值平均验证损失并披露 AR（仅 LM）与 PSD（S1+S2 联合）不可跨臂比 NLL；补齐正例误拒率（`n=350`）与拒答 F1；将单 KV 批处理指标规范为一致率并给足原生 `100.0%` 与 `K=32` 拆解；修正中文 `subrun` 译名并在顶部明示旧版 `v1.2.4` 数字已撤。同步提供 [中文工程技术报告精读版 (`v1.3.1`)](paper/zh/Pointer-Slot-Decoding_中文工程技术报告精读_v1.3.1.md)。
- **`2026-12-27` · Release `v1.3.0`（工程技术报告版）：** 全面将仓库、官网（`psd.bakeyzhang.dev`）、中英文 PDF 与 `CITATION.cff`（`type: report`）改版为开源工程技术报告与踩坑复盘；勘误 `MNN-Pocket-0.3B` 精确去重绑定参数量（`302.831M` = `0.303B`）；将旧版 `v1.2.x` 合成表全部移入历史归档附录。旧 tag [`v1.2.4`](https://github.com/yes999zc/pointer-slot-decoding/releases/tag/v1.2.4) 原样保留。
- **`2026-12-22` · 纯 MLX 打包 4-Bit 运行时与权重上线：** 发布零 PyTorch 依赖的纯 MLX 4-bit 运行时（[`mlx_runtime.py`](src/ptrslot/backends/mlx_runtime.py)、[`export_mlx_4bit.py`](scripts/export_mlx_4bit.py)、[`demo_mlx_4bit.py`](examples/demo_mlx_4bit.py)、[`EDGE_MLX_BENCH_REPORT.md`](docs/EDGE_MLX_BENCH_REPORT.md)）及同硬件 M2 Ultra 带宽实测。

---

<a id="architecture"></a>
## 1. 单 KV 架构与代码实现（`src/ptrslot/`）

<p align="center">
  <img src="docs/assets/fig1_architecture.png" alt="Pointer-Slot Decoding (PSD) 单骨干、单 KV 架构" width="96%"/>
</p>

PSD 在同一个未修改的标准因果语言模型（`MNN-Pocket-0.3B` [`302.831M` 绑定参数] 或 `Qwen3-4B`）与同一份共享 KV 缓存上完成工具路由与参数生成，无需自定义 2D 注意力掩码，也不扩展词表：
- **阶段 1A（可缓存目录前缀 + 带标签选项哨兵）：** 逐位一致复用目录前缀 KV，追加转义后的用户指令与 `<|box_start|>#i id label<|box_end|>` 哨兵，由轻量 FP32 单位 RMSNorm 双线性指针头（0.3B 仅 `2.04 MB`，4B 为 `5.90 MB`）打分。
- **阶段 1B（多槽位边界间隔路由）：** 轻量 FP32 级联 MLP 结合指针统计与边界间隔（`Δ_bnd = min(H) - max(M)`）决策 `exec` / `abstain` / `escalate`，拒答时零词元早退。
- **阶段 2（单 KV 注入前缀 + 短参数受限解码）：** 进入 `exec` 后把选中槽位前缀直接注入同一 KV 缓存，仅解码短语法受限参数（构造性保证 `0.00%` 目录外越界 ID）。

---

<a id="mlx-edge-runtime"></a>
## 2. 纯 MLX 打包 4-Bit 运行时与 M2 Ultra 真机带宽真相

数据中心 GPU 上的 BF16 伪量化会掩盖真实内存带宽开销。以下全部数据均在 **Apple M2 Ultra（`64 GB` 统一内存、`800 GB/s` 带宽、零 PyTorch：`sys.modules["torch"] = None`）** 上，基于同一份真实打包 4-bit `model.safetensors` 逐样本交替实测所得（详见 [`EDGE_MLX_BENCH_REPORT.md`](docs/EDGE_MLX_BENCH_REPORT.md)、[`mlx_m2ultra_ar_vs_psd_latency.json`](experiments/phase14_mlx/mlx_m2ultra_ar_vs_psd_latency.json)）。

### 部署包体积与本机一致性（真实 4-Bit MLX，零 PyTorch）
- **核心包总大小：** **`169.15 MiB`**（`162.60 MiB` 打包 `uint32` group-64 仿射 4-bit 权重 [较 BF16 缩小 `3.55×`] + `1.95 MiB` 精确 FP32 外部头 + `4.60 MiB` 分词器与元数据）。
- **内存与启动：** 冷加载 `379.9–440.6 ms`；Demo 峰值 `402.9 MiB` RSS / `415.7 MiB` Metal；全量 `N=600` 评测峰值 `428.4 MiB` RSS / `1,166.6 MiB` Metal。
- **本机 MPS 伪量化一致率（`N=64`）：** 路由 `98.44%`、工具 ID `98.44%`、端到端解析一致 `96.88%`。

### 同硬件 M2 Ultra 4-Bit 交替实测：`AR+GBNF` vs. `PSD`（热 KV，`K=32`）

| 切片（`K=32`，M2 Ultra 4-Bit MLX） | N | `AR+GBNF` 端到端 p50 | `PSD` 端到端 p50（对齐 / 实测） | 节省词元数 | `PSD` 对 `AR`（`p50`） |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **拒答（3-tok `ABSTAIN` 对 0-tok 早退）** | 32 | **30.46 ms** | 39.49 ms / 41.24 ms | `3.00` | `0.77×` / `0.74×` *（AR 更快）* |
| **升级（4-tok 对 0-tok 早退）** | 12 | **34.54 ms** | 39.13 ms / 41.36 ms | `4.00` | `0.88×` / `0.84×` *（AR 更快）* |
| **单工具执行** | 24 | 109.32 ms | 111.12 ms / **95.40 ms** | `5.21` | `0.98×` / `1.15×` *（持平拐点）* |
| **自然流量混合（`65/25/10`）** | 32 | 94.99 ms | 96.84 ms / **84.96 ms** | `5.78` | `0.98×` / `1.12×` *（持平拐点）* |
| **并行双工具执行** | 16 | 243.48 ms | **221.54 ms** / **223.95 ms** | **`12.38`** | **`1.10×`** / **`1.09×`** *（PSD 更快）* |

**带宽真相结论：** PSD 在每个切片上都能缩短阶段 2 解码时间（自然流量 `58.83 ms` 对 `81.81 ms`）并将语法掩码耗时减半（`2.42 ms` 对 `6.70 ms`），**但**其长达 `~361` 词元的 `entity_first` 哨兵后缀比 AR（`~45` 词元）多花 `+24.8 ms` 热预填充。在 `800 GB/s` 内存带宽、0.3B 4-bit 每词元仅 `~4.5 ms` 的 M2 Ultra 上，**真实盈亏平衡点在约 5–6 个节省词元**。Eager HuggingFace PyTorch 在 A100 上测出的 `3×+` 提速，很大程度来自 Python 逐步调度开销（`~55.4 ms/词元`），不能直接视作端侧真实硬件提速。

---

<a id="bfcl-postmortem"></a>
## 3. BFCL v4 洁净复验踩坑复盘（官方 8 子集数据、自定义工具互斥切分）

剔除所有历史合成捷径后，我们基于**官方全部 8 个 BFCL v4 子集数据**（`simple`、`live_simple`、`multiple`、`live_multiple`、`parallel`、`parallel_multiple`、`irrelevance`、`live_irrelevance`）重新构造了**自定义工具连通分量互斥切分**（`train=2,404 / valid=516 / test=515`，正样本 `350` + 拒答 `165`，原题等字数切片 `n=328`；**不可与官方 BFCL 榜单直接对比**），采用对称 `tie_eps=1e-6` 与真实编译 `xgrammar==0.2.9` 在 A100-80GB 上实测（`MNN-Pocket-0.3B`，`302.831M` 绑定参数，`seed=42`）。本轮扫描在第 4 个实验子运行（`AR+GBNF W4A16 PTQ` 在 `K=32` 上）触发溢出后中止，完整保留前 3 个实验子运行（均跑完全部 8 个子集）：

| 指标（`MNN-Pocket-0.3B`，`seed=42`，A100-80GB） | `AR+GBNF (BF16)` | `PSD (BF16)` | `PSD (W4A16 PTQ)` |
| :--- | :---: | :---: | :---: |
| 第 50 步 `mean_loss` / `grad_norm` | `1.5627` / **`1.92`** | `4.1435` / `90.01` | *（0 轮 PTQ）* |
| 平均验证集损失 *（越低越好；AR/PSD 口径不同不可跨臂比）* | `0.0851` *（仅 LM）* | `0.7226` *（S1+S2 联合）* | `0.8234` *（S1+S2 联合）* |
| 原生 8 子集总 AST 准确率（`N=515`） | **`54.0%`** | `48.0%` | `45.4%` |
| 原生正样本 AST（`n=350`）/ 阶段 1 选槽精确率 | **`41.1%`** / **`75.1%`** | `28.6%` / `66.6%` | `23.1%` / `53.4%` |
| 选对工具后的条件阶段 2 吐参数（Arg-EM） | **`54.8%`**（`144/263`） | `42.9%`（`100/233`） | `N/A` |
| 原生拒答召回率（仅 `n=165` 拒答子集） | `81.2%`（`134/165`） | **`89.1%`**（`147/165`） | **`92.7%`**（`153/165`） |
| 正例误拒率（`n=350`）/ 拒答 F1 | **`15.7%`** / `75.7%` | `20.6%` / **`76.6%`** | `28.9%` / `73.0%` |
| 原题等字数切片总准确率（`n=328`） | **`64.3%`** | `59.1%` | `57.9%` |
| 零样本 `K=32` 正样本 AST / 阶段 1 选槽（`n=350`） | **`11.7%`** / **`20.3%`** | `0.3%` / `2.3%` | `0.3%` / `2.0%` |
| Eager PyTorch 原生 p50 耗时 / 平均词元 | `1,065.8 ms` / `38.7` | **`336.7 ms`（`3.17×`）** / **`23.6`** | **`277.9 ms`** / **`20.6`** |
| 单 KV（`bs=1`）与批处理一致率（`N=64`：32 原生 / 32 K32） | `93.75%`（`100%`/`87.5%`） | `95.31%`（`100%`/`90.6%`） | `92.19%`（`90.6%`/`93.8%`） |

*（注：原训练日志把 `valid_nll_score` 记为 `-mean_loss` 供选优；因 AR 仅算 LM 损失而 PSD 算 S1+S2 联合损失，请以「条件 Stage-2 Arg-EM」做跨臂吐参对比。单 KV 批处理一致率在原生 BF16 切片上双臂均为严格 `100.0%` [`32/32`]，剩余 4.7–7.8% 差异来自 BF16 左填充批处理矩阵乘/SDPA 浮点归约顺序改变边界步贪心 argmax。）*

### 四条工程踩坑根因与修法
1. **联合训练梯度压制（`grad_norm=90.01` 饿死 Stage-2 LoRA）：** 指针头在投影前未归一化原始末层隐状态（把 `LayerNorm` 放在了线性投影之后），引发 `90.01` 梯度峰值，共享 `clip_grad_norm_(1.0)` 把 Stage-2 LoRA 更新压小约 90 倍，直接导致连 Stage-1 选对工具后的条件 Arg-EM 都跌了 `-11.9 pp`（`42.9%` 对 `54.8%`）。**修法**：投影前强制 `RMSNorm` + 指针头与 LoRA 独立梯度裁剪（或冻结底座）+ 第 50 步异常 `grad_norm` 硬熔断。
2. **短目录头在 0.3B 高各向异性下零样本 `K=32` 塌陷：** 仅用 `K=1..6` 训练的 128 维新指针头零样本测 6k 词元 `K=32` 跌到 `2.3%`（低于随机 `3.1%`），且原生集上已随工具数单调掉点（`K=2: 79.2% → K=5: 30.3%`）；`MNN-Pocket-0.3B` 末层实体非对角余弦高达 `0.937`（中心化后降为 `0.243`）。**修法**：大目录优先用外部 BM25/双塔检索先剪枝，或在训练分布中对称加入多干扰项并做中层特征中心化。
3. **Eager PyTorch 加速比失真：** `3.17×` 大部分是 Python 逐步推理开销放大，真实 4-bit MLX 看第 2 节。
4. **4-Bit GBNF 超大整数溢出：** 4-bit PTQ + JSON Schema `type: "integer"` 约束下模型生成超 309 位合法大整数，评测器调用 `math.isfinite(float(pred))` 直接触发 `OverflowError`。**修法**：`math.isfinite` 仅对 `float` 执行，整数直接比较，上云前用 400 位大整数做模糊测试。

---

<a id="decision-guide"></a>
## 4. 工程选型建议（什么时候不该用 PSD）

| 场景 | 推荐默认方案 | 原因 |
| :--- | :--- | :--- |
| 小目录（`K <= 6`）、深嵌套 JSON 参数、通用对话 | **标准 `AR+GBNF`（XGrammar）**（按需配轻量 LoRA） | 指针消歧增益小，紧凑槽位语法反而偏离预训练 JSON 先验。 |
| 大目录（`K >= 16–32`）且无大目录专门训练数据 | **外部 BM25 / 双塔检索** → 裁剪目录后交 `AR+GBNF` | 短目录指针头零样本必崩，裁剪干扰工具还能净化 Stage-2 KV。 |
| 高带宽 4-bit 端侧（如 M2 Ultra）追求极速拒答 | **首词元校准 `AR+GBNF` 早退**（卡 `P("[]"\|prompt)`） | 无需 PSD 的 `+24.8 ms` 长后缀税（`30.46 ms` vs `39.49 ms`）。 |
| 垂直闭环目录、强需构造性 0% 越界 ID 与长并行省词元 | **PSD**（须带投影前 `RMSNorm`、解耦裁剪与外部策略层） | 构造性保证 `0.00%` 越界 ID，拒答精准，省下 `>= 6–12` 词元时 4-bit MLX 提速约 `1.10×`。 |

---

<a id="legacy-archive"></a>
## 5. 旧版 `v1.2.x` 历史归档与事后审计披露

<details>
<summary><strong>点击展开事后审计缺陷披露与 <code>v1.2.4</code> 历史归档说明（不可作学术 SOTA 结论）</strong></summary>

<br/>

事后独立审计在旧版 `v1.1.0–v1.2.4` 基准脚本中发现四项方法学缺陷：
1. 旧版 `bfcl_mcp.py` 与 `gui_control.py` 存在 `99.44%–100%` 盲猜捷径（20 行正则可解）；
2. 旧版 5 子集 `bfcl_official.py` 缺失 `simple`/`live_simple`，形成 `99.16%` `K=1` + 长度盲猜捷径；
3. 旧版 `ar_qat.py` 与 PSD 存在非对称 `tie_eps`（`0.005` 对 `1e-6`）；
4. 旧版 `BalancedJsonValueGrammar` 仅查括号配平而非完整 JSON Schema（区别于编译型 `xgrammar==0.2.9`）。

仓库内原有 `experiments/` JSON 日志与 `paper/tables/*.tex` / `paper/figures/*.pdf` 原样保留仅用于历史追溯与 `generate_paper_assets.py --verify` 校验，详见 [`tech_report_zh.pdf`](https://github.com/yes999zc/pointer-slot-decoding/releases/download/v1.3.1/tech_report_zh.pdf) 附录 A 与不可变归档 tag [`v1.2.4`](https://github.com/yes999zc/pointer-slot-decoding/releases/tag/v1.2.4)。

</details>

---

<a id="model-zoo"></a>
## 6. 开源原型权重

| 权重包 | 骨干与体积 | 定位与适用边界警告 | 下载与脚本 |
| :--- | :--- | :--- | :--- |
| **PSD-0.3B-MCP** *（Apache-2.0）* | `MNN-Pocket-0.3B`（`302.831M` 绑定参数）+ `2.04 MB` FP32 头 | **仅限模板英文原型**（2,400 条合成英文训练；未领域微调时在公开 `BFCL v3 live` 上默认覆盖率仅 `0.6%`） | [Hugging Face](https://huggingface.co/Bask2021/pointer-slot-decoding-0.3b-mcp) · [ModelScope](https://www.modelscope.ai/models/CONG_ZHANG/pointer-slot-decoding-0.3b-mcp) · [`demo_mcp_03b.py`](examples/demo_mcp_03b.py) |
| **PSD-0.3B-MCP 纯 MLX 4-Bit** *（Apache-2.0）* | 打包 `uint32` `162.60 MiB` + `1.95 MiB` FP32 头（共 `169.15 MiB`） | **零 PyTorch Apple Silicon 参考运行包**（`402.9–428.4 MiB` RSS；域外局限同上） | [Hugging Face](https://huggingface.co/Bask2021/pointer-slot-decoding-0.3b-mcp-mlx-4bit) · [ModelScope](https://www.modelscope.ai/models/CONG_ZHANG/pointer-slot-decoding-0.3b-mcp-mlx-4bit) · [`demo_mlx_4bit.py`](examples/demo_mlx_4bit.py) |

---

<a id="quickstart"></a>
## 7. 快速上手与校验

```bash
git clone https://github.com/yes999zc/pointer-slot-decoding.git
cd pointer-slot-decoding
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,paper]"

# 运行零 PyTorch 打包 4-bit MLX 本地 Demo（Apple Silicon）
huggingface-cli download Bask2021/pointer-slot-decoding-0.3b-mcp-mlx-4bit --local-dir ./psd-0.3b-mcp-mlx4
python3 examples/demo_mlx_4bit.py --model-dir ./psd-0.3b-mcp-mlx4

# CPU 端全套测试、代码检查、归档产物核验与隐私卫生检查
env -u PYTHONPATH pytest
env -u PYTHONPATH ruff check src tests scripts experiments/scripts examples
env -u PYTHONPATH python3 experiments/scripts/generate_paper_assets.py --verify
env -u PYTHONPATH python3 scripts/check_repo_hygiene.py
```

---

<a id="citation"></a>
## 引用与开源协议

```bibtex
@techreport{zhang2026pointer,
  title         = {Pointer-Slot Decoding (PSD): An Engineering Technical Report on Single-KV Tool Routing, Constrained Argument Decoding, and Packed 4-Bit Edge Inference},
  author        = {Zhang, Cong},
  institution   = {Independent Researcher},
  year          = {2026},
  month         = dec,
  number        = {v1.3.1},
  doi           = {10.5281/zenodo.25436807},
  url           = {https://doi.org/10.5281/zenodo.25436807},
  note          = {Open-Source Engineering Technical Report & Postmortem. Code: https://github.com/yes999zc/pointer-slot-decoding | Project Page: https://psd.bakeyzhang.dev}
}
```

- **作者：** CONG ZHANG（张聪）· 独立研究者 · `bakeyzhang.dev` · `zhangcong1985@gmail.com` · [`CITATION.cff`](CITATION.cff)
- **开源协议：** [Apache License 2.0](LICENSE)
- **隐私边界：** 仓库不含私有家庭数据与真实实体 ID，由 [`scripts/check_repo_hygiene.py`](scripts/check_repo_hygiene.py) 自动校验。

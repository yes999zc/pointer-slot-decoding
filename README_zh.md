<div align="center">

# Pointer-Slot Decoding (PSD) 2.0

### *可扩展静态 KV 路由、保形剪枝与零填充 4-Bit 端侧量化*

**[English](README.md) · [简体中文](README_zh.md)**

<p>
  <a href="https://psd.bakeyzhang.dev"><img src="https://img.shields.io/badge/项目主页-psd.bakeyzhang.dev-1E40AF.svg?logo=githubpages&logoColor=white" alt="项目主页"></a>
  <a href="https://github.com/yes999zc/pointer-slot-decoding/actions/workflows/verify-psd2.yml"><img src="https://github.com/yes999zc/pointer-slot-decoding/actions/workflows/verify-psd2.yml/badge.svg" alt="Verify PSD 2.0"></a>
  <a href="https://doi.org/10.5281/zenodo.25436807"><img src="https://zenodo.org/badge/github/1503899180.svg" alt="Zenodo DOI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-0A6B63.svg" alt="Apache-2.0 License"></a>
</p>

<p>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB.svg?logo=python&logoColor=white" alt="Python 3.11+"></a>
  <a href="verification_v2/README.md"><img src="https://img.shields.io/badge/核心验证-三大支柱全部通过-16A34A.svg" alt="核心验证通过"></a>
  <a href="docs/EDGE_MLX_BENCH_REPORT.md"><img src="https://img.shields.io/badge/纯_MLX_4--Bit-169.15_MiB-1E40AF.svg" alt="纯 MLX 4-Bit 169.15 MiB"></a>
  <a href="https://psd.bakeyzhang.dev/v1.3.1.html"><img src="https://img.shields.io/badge/历史归档-v1.3.1-B45309.svg" alt="v1.3.1 历史归档"></a>
</p>

**[项目主页 (`psd.bakeyzhang.dev`)](https://psd.bakeyzhang.dev) · [英文 PDF (`v2.0.1`)](https://github.com/yes999zc/pointer-slot-decoding/releases/latest/download/psd2_tech_report_en.pdf) · [中文 PDF (`v2.0.1`)](https://github.com/yes999zc/pointer-slot-decoding/releases/latest/download/psd2_tech_report_zh.pdf) · [核心验证套件 (`verification_v2/`)](verification_v2/README.md) · [研究母站 (`bakeyzhang.dev`)](https://bakeyzhang.dev)**

<br/>

<img src="docs/assets/psd2_how_it_works_zh.svg" alt="一图看懂 Pointer-Slot Decoding (PSD) 2.0 工作原理：单个 4-bit 底座、一份可复用分块 KV 缓存与三大静态 KV 核心机制" width="98%"/>

</div>

> **仓库范围（`v2.0.1`）：**
> Pointer-Slot Decoding（PSD）以单块共享静态 KV 缓存上的轻量 FP32 指针读出，替代大模型逐词元拼写工具名与重复预填充 Schema。本仓库承载聚焦版 **《PSD 2.0 技术报告》**、**三大静态 KV 核心纯 CPU 数学与矩阵验证套件（`verification_v2/`）**、**零 PyTorch 打包 4-bit Apple MLX 运行时（`src/ptrslot/backends/mlx_runtime.py`）** 以及项目主页（[psd.bakeyzhang.dev](https://psd.bakeyzhang.dev)）。Apple M2 Ultra 真机 MLX 实测与纯 CPU 5 种子理论验证严格独立呈现。

---

## 1. 朴素基线对比与核心静态 KV 架构图

<div align="center">
  <img src="docs/assets/psd2_before_after_zh.svg" alt="朴素基线与 PSD 2.0 静态 KV 核心机制实测对比" width="98%"/>
  <br/><br/>
  <img src="docs/assets/psd2_architecture.svg" alt="Pointer-Slot Decoding (PSD) 2.0 核心静态 KV 推理架构图" width="98%"/>
</div>

---

## 2. 三大静态 KV 核心验证支柱

以下三项底座机制均包含闭式证明、显式证伪反例与 5 种子（`42..46`）纯 CPU 矩阵核验，可通过 `python3 verification_v2/run_all_audits.py` 一键复核：

| 核心支柱 | 目录 | 关键纯 CPU 冻结指标 | 证伪 / 对比基线 | 适用边界 |
| :--- | :--- | :--- | :--- | :--- |
| **动态分块 KV、统一 RoPE 对齐与在线岭白化** | [`dynamic_block_kv/`](verification_v2/dynamic_block_kv/) | 统一 RoPE `91.15%`（$N=500, \rho=0.96$）；$\lambda^*=0.004359$ `85.61%`；Sherman-Morrison 热插拔 `62.26 µs`（`2.42×`，`0/15,000` 条件数违例）；灰区两跳省 `87.93%` KV（`0.81%` 对 扁平 `0.78%`） | 朴素 RoPE `35.10%`；因果前缀 `43.40%`；无正则 `1.65%`；Top-1 误差底 `21.76%` | 白化显著增益（`+14.75` 至 `+51.80 pp`）源于非归一化键（$\sigma_u > 0$） |
| **扩展实数域 `Mondrian-k` 保形剪枝与三态端云升级** | [`conformal_pruning/`](verification_v2/conformal_pruning/) | `99.26%` 覆盖（$k=6$ 为 `99.31%`），均值 `4.89` 槽（`99.02%` 压缩，较 RAG 小 `10.86×`）；三态帕累托降本 `38.5×`（`0.273` 对 `10.531`），选择性误执 `0.47%`，OOV-ASK F1 `95.90%` | 朴素逐槽 `57.60%`（$k=8, \alpha=0.05$）；单向量 RAG `53.15` 槽 | 域内校准集须剔除域外（OOV）样本 |
| **零填充 Paley-Kronecker 4-Bit 量化与 BF16 下溢界** | [`quantized_capacity/`](verification_v2/quantized_capacity/) | `0%` 填充 $H_{28}\otimes H_{32}$（$d=896$）与 $H_{20}\otimes H_{128}$（$d=2560$），内积误差 `3.997e-15`；$\alpha=2.0$ 离群救回 `100.00%`；$d=896$ 3-bit 悬崖 `100.0%`；FP32 对数域下溢 `0.00%`（`+5.04` 比特，内存仅增 `0.54%`） | 原始 4-bit `1.33%`；原始 3-bit `24.0%`；BF16 $2^{-9}$ 尾部下溢 `51.61%` | 打包前须将正交矩阵 $Q$ 离线融合进相邻线性层权重 |

---

## 3. 端侧真机基线、配套零训练代理与历史归档

- **纯 MLX 打包 4-Bit 运行时（`src/ptrslot/backends/mlx_runtime.py`）：** `169.15 MiB` 核心磁盘包、零 PyTorch 依赖（Apple M2 Ultra 运行内存 `402.9–428.4 MiB`），与 PyTorch W4A16 一致性 `96.88%`，实测揭示约 `5–6` 词元真实盈亏平衡点（并行双工具 `1.09×–1.10×`，3 词元拒答 `0.77×`），详见 [`docs/EDGE_MLX_BENCH_REPORT.md`](docs/EDGE_MLX_BENCH_REPORT.md)。
- **配套黑盒 MCP 代理（`mcp-sifter`）：** 若需在不微调任何模型权重的前提下，将在线岭白化与保形剪枝直接部署于现有 MCP 服务端之前，请访问独立项目 **[mcpsifter.bakeyzhang.dev](https://mcpsifter.bakeyzhang.dev)** 与 **[`yes999zc/mcp-sifter`](https://github.com/yes999zc/mcp-sifter)**（DOI [`10.5281/zenodo.25775704`](https://doi.org/10.5281/zenodo.25775704)）。
- **历史版本归档（`v1.3.1` / `v1.2.4`）：** 保留于 **[`psd.bakeyzhang.dev/v1.3.1.html`](https://psd.bakeyzhang.dev/v1.3.1.html)** 与源码标签 [`v1.3.1`](https://github.com/yes999zc/pointer-slot-decoding/tree/v1.3.1) / [`v1.2.4`](https://github.com/yes999zc/pointer-slot-decoding/tree/v1.2.4)。

---

## 4. 本地一键校验（纯 CPU）

```bash
# 1. 一键校验 SHA-256、AST 洁净度、三大核心冻结 JSON 定理与官网/宏一致性（纯标准库，< 2 秒）
python3 verification_v2/run_all_audits.py

# 2. 仓库卫生校验（体积上限、禁用二进制后缀、零隐私与密钥泄露）
python3 scripts/check_repo_hygiene.py

# 3. 可选：安装完整包并运行单元测试
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,paper]"
pytest
```

---

## 引用、贡献与开源协议

```bibtex
@techreport{zhang2026psd2,
  title         = {Pointer-Slot Decoding (PSD) 2.0: Scalable Static-KV Routing, Conformal Pruning, and Zero-Padding 4-Bit Edge Quantization},
  author        = {Zhang, Cong},
  institution   = {Independent Researcher},
  year          = {2026},
  month         = dec,
  number        = {v2.0.1},
  doi           = {10.5281/zenodo.25436807},
  url           = {https://doi.org/10.5281/zenodo.25436807},
  note          = {Open-Source Technical Report & Static-KV Core Verification Suite. Code: https://github.com/yes999zc/pointer-slot-decoding | Project Page: https://psd.bakeyzhang.dev}
}
```

- **作者：** Cong Zhang（张聪）· 独立研究者 · [bakeyzhang.dev](https://bakeyzhang.dev) · [psd.bakeyzhang.dev](https://psd.bakeyzhang.dev) · [github.com/yes999zc](https://github.com/yes999zc) · [`CITATION.cff`](CITATION.cff)
- **参与贡献与安全披露：** [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`SECURITY.md`](SECURITY.md) · [GitHub Discussions](https://github.com/yes999zc/pointer-slot-decoding/discussions) · [Issues](https://github.com/yes999zc/pointer-slot-decoding/issues)
- **开源协议：** [Apache License 2.0](LICENSE)

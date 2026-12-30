<div align="center">

# Pointer-Slot Decoding (PSD) 2.0

### *多槽静态 KV 路由、端侧压缩与确定性护栏架构*

**[English](README.md) · [简体中文](README_zh.md)**

<p>
  <a href="https://psd.bakeyzhang.dev"><img src="https://img.shields.io/badge/项目主页-psd.bakeyzhang.dev-1E40AF.svg?logo=githubpages&logoColor=white" alt="项目主页"></a>
  <a href="https://github.com/yes999zc/pointer-slot-decoding/actions/workflows/verify-psd2.yml"><img src="https://github.com/yes999zc/pointer-slot-decoding/actions/workflows/verify-psd2.yml/badge.svg" alt="Verify PSD 2.0"></a>
  <a href="https://doi.org/10.5281/zenodo.25436807"><img src="https://zenodo.org/badge/github/1503899180.svg" alt="Zenodo DOI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-0A6B63.svg" alt="Apache-2.0 License"></a>
</p>

<p>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB.svg?logo=python&logoColor=white" alt="Python 3.11+"></a>
  <a href="verification_v2/README.md"><img src="https://img.shields.io/badge/验证套件-M1--M9_全部通过-16A34A.svg" alt="M1-M9 验证通过"></a>
  <a href="docs/EDGE_MLX_BENCH_REPORT.md"><img src="https://img.shields.io/badge/纯_MLX_4--Bit-169.15_MiB-1E40AF.svg" alt="纯 MLX 4-Bit 169.15 MiB"></a>
  <a href="https://psd.bakeyzhang.dev/v1.3.1.html"><img src="https://img.shields.io/badge/历史归档-v1.3.1-B45309.svg" alt="v1.3.1 历史归档"></a>
</p>

**[项目主页 (`psd.bakeyzhang.dev`)](https://psd.bakeyzhang.dev) · [英文 PDF (`v2.0.0`)](https://github.com/yes999zc/pointer-slot-decoding/releases/latest/download/psd2_tech_report_en.pdf) · [中文 PDF (`v2.0.0`)](https://github.com/yes999zc/pointer-slot-decoding/releases/latest/download/psd2_tech_report_zh.pdf) · [9 模块验证套件 (`verification_v2/`)](verification_v2/README.md) · [研究母站 (`bakeyzhang.dev`)](https://bakeyzhang.dev)**

<br/>

<img src="docs/assets/psd2_how_it_works_zh.svg" alt="Pointer-Slot Decoding (PSD) 2.0 一图读懂：单块静态 KV 缓存串起四层确定性模块" width="98%"/>

</div>

> **仓库范围（`v2.0.0`）：**
> 本仓库承载 **《PSD 2.0 技术报告》**、**9 模块纯 CPU 数学与矩阵验证套件（`verification_v2/`，`M1–M9`）**、**零 PyTorch 打包 4-bit Apple MLX 运行时（`src/ptrslot/backends/mlx_runtime.py`）** 以及项目主页（[psd.bakeyzhang.dev](https://psd.bakeyzhang.dev)）。Apple M2 Ultra 真机 MLX 实测与纯 CPU 5 种子理论验证分别独立呈现。

---

## 1. 架构对比与四层全景图

<div align="center">
  <img src="docs/assets/psd2_before_after_zh.svg" alt="传统文本生成与 PSD 2.0 单静态 KV 架构前后对比" width="98%"/>
  <br/><br/>
  <img src="docs/assets/psd2_architecture.svg" alt="Pointer-Slot Decoding (PSD) 2.0 四层多槽静态 KV 架构图" width="98%"/>
</div>

---

## 2. 九模块验证矩阵（`M1–M9`）

以下 9 个模块均包含闭式证明、显式反例与 5 种子（`42..46`）纯 CPU 矩阵核验，可通过 `python3 verification_v2/run_all_audits.py` 一键复核：

| 层级 | 模块 | 核心机制 | 关键纯 CPU 冻结指标 | 适用边界 |
| :--- | :--- | :--- | :--- | :--- |
| **第一层** | **M1** (`track_a`) | 动态分块 KV、统一 RoPE 与在线岭白化 | `85.61%` 对 无正则 `1.65%`；热插拔 `62.26 µs`（`2.42×`）；灰区 Two-Hop 省 `87.93%` KV | 白化增益要求真实非归一化键（$\sigma_u > 0$） |
| **第一层** | **M2** (`track_b`) | `Mondrian-k` 保形剪枝与三态帕累托路由 | `99.26%` 覆盖、`4.89` 工具（较 RAG 小 `10.86×`）；较 500 工具全云省 `38.5×` 成本 | 域内校准集须剔除域外样本 |
| **第二层** | **M3** (`track_c`) | `0%`-Padding Paley-Kronecker Hadamard 4-Bit 量化 | 离群点救回 `1.33% -> 100.00%`；FP32 对数域 `0.00%` 下溢对 BF16 `51.61%` | 实机部署前需将正交矩阵 $Q$ 吸收进相邻线性层 |
| **第二层** | **M4** (`track_d`) | 稀疏 MoE 零 SGD 次模雕刻与混合注意力注水定律 | `10%` 预算 `97.19%` EM 对 权重范数 `25.91%`（`+71.28 pp`）；Lazy Greedy 提速 `79.01×` | 开放词表生成 KL 高，须配白盒槽卡出词 |
| **第三层** | **M5** (`track_1`) | 混合 $\mathbb{R}^C \times (S^1)^C$ 流形绑定与 `PSGuard-v2` | 4,500 盲测 `90.53%` EM；克隆降 `94.23%`；微距跨午夜 `91.07%` 对 宽半径 `34.27%` | 开放自由长文本交 Stage-2 短解码 |
| **第三层** | **M6** (`track_2`) | 跨轮原子溯源寄存器、Rank-16 偏序与 `DAG-Guard` | 8 轮 EM `99.60%`（`0 B` KV 增长）；`400/400` 匹配精确全局最优；`0.00%` 环路 | 对称环路平局（$\Delta_{\mathrm{FAS}}<0.25$）升级澄清 |
| **第三层** | **M7** (`track_e`) | 2D/3D 精确最小空间核（$r^*=6/8$）与 `Spatial-Guard` | 2-Hop 次序 `97.50%`；2D `0.343 ms` / 3D `0.270 ms` 护栏均 `0.00%` 物理违例 | 依赖 DOM / SE(3) 结构化几何框输入 |
| **第四层** | **M8** (`track_f`) | ASR 双通道最优融合与 `PIRC-1..4` 零互信息防火墙 | `w*_phon=0.4322`；白盒 PGD 劫持 `0.00%` 对 漏底层掩码 `99.90%`；`0.0000` bit MI | 多轮隔离须启用显式块来源注意力掩码 |
| **第四层** | **M9** (`track_g`) | 动态 ReAct `Field-Delta Keying`、POMDP 与 `Loop-Guard` | 真实 JSON 信噪比 `1,227.9×`；较全云降本 `63.86%`；`0.00%` 环路超时与零误杀 | 窗口 $W$ 须配 $O(1)$ Brent 锚点防长周期 |

---

## 3. 端侧真机基线、配套零训练代理与历史归档

- **纯 MLX 打包 4-Bit 运行时（`src/ptrslot/backends/mlx_runtime.py`）：** `169.15 MiB` 核心包、零 PyTorch 依赖（Apple M2 Ultra 运行内存 `402.9–428.4 MiB`），实测揭示约 `5–6` 词元真实盈亏平衡点（并行双工具 `1.09×–1.10×`，3 词元拒答 `0.74×–0.77×`），详见 [`docs/EDGE_MLX_BENCH_REPORT.md`](docs/EDGE_MLX_BENCH_REPORT.md)。
- **配套黑盒 MCP 代理（`mcp-sifter`）：** 基于本文 M1–M2 与 M8–M9 原理实现的零微调透明 MCP 路由网关，独立维护于 **[mcpsifter.bakeyzhang.dev](https://mcpsifter.bakeyzhang.dev)** 与 **[`yes999zc/mcp-sifter`](https://github.com/yes999zc/mcp-sifter)**（含独立技术报告与跨目录实测）。
- **历史版本归档（`v1.3.1` / `v1.2.4`）：** 保留于 **[`psd.bakeyzhang.dev/v1.3.1.html`](https://psd.bakeyzhang.dev/v1.3.1.html)** 与源码标签 [`v1.3.1`](https://github.com/yes999zc/pointer-slot-decoding/tree/v1.3.1) / [`v1.2.4`](https://github.com/yes999zc/pointer-slot-decoding/tree/v1.2.4)。

---

## 4. 本地一键校验（纯 CPU）

```bash
# 1. 一键校验 M1–M9 的 SHA-256、AST 洁净度、冻结 JSON 定理与官网/宏一致性（纯标准库，< 2 秒）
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
  title         = {Pointer-Slot Decoding (PSD) 2.0: Multi-Slot Static-KV Routing, Edge Compression, and Deterministic Guard Architectures},
  author        = {Zhang, Cong},
  institution   = {Independent Researcher},
  year          = {2026},
  month         = dec,
  number        = {v2.0.0},
  doi           = {10.5281/zenodo.25436807},
  url           = {https://doi.org/10.5281/zenodo.25436807},
  note          = {Open-Source Technical Report & 9-Module Verification Suite. Code: https://github.com/yes999zc/pointer-slot-decoding | Project Page: https://psd.bakeyzhang.dev}
}
```

- **作者：** Cong Zhang（张聪）· 独立研究者 · [bakeyzhang.dev](https://bakeyzhang.dev) · [psd.bakeyzhang.dev](https://psd.bakeyzhang.dev) · [github.com/yes999zc](https://github.com/yes999zc) · [`CITATION.cff`](CITATION.cff)
- **参与贡献与安全披露：** [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`SECURITY.md`](SECURITY.md) · [GitHub Discussions](https://github.com/yes999zc/pointer-slot-decoding/discussions) · [Issues](https://github.com/yes999zc/pointer-slot-decoding/issues)
- **开源协议：** [Apache License 2.0](LICENSE)

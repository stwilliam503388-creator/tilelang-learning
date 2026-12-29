# TileLang 昇腾 950 赋能教程

基于 **TileLang 原生社区**（[tile-ai/tilelang](https://github.com/tile-ai/tilelang)，main 分支）的**昇腾 950 后端**整理的赋能材料。面向需要在华为昇腾 950 NPU 上用 TileLang 开发高性能算子的工程师。

## 定位

- 全部内容取自原生仓库的两份官方材料：
  - `tilelang/ascend/README.md` —— 昇腾 950 backend guide（唯一系统文档）
  - `examples/ascend/` —— 官方可运行示例
- 昇腾 950 后端于 v0.1.15（#3308）合入原生仓库，v0.1.16 大幅扩展（PTO 后端、VMI、SIMD 等）。

## 与其它资料的区分

| 资料 | 内容 |
|---|---|
| 本仓库 | TileLang 昇腾 950 后端（TVM 底座，AscendC/PTO 双代码生成） |
| tilelang-ascend 独立仓库 | 面向 A2/A3（910B），非 950 |
| Triton 系列课程 | Triton 编程模型，非 TileLang |
| AscendNPU-IR | 基于 MLIR 的编译器路线，非 TileLang |

## 目录结构

```
.
├── README.md          # 本文件
├── docs/              # 赋能教程（8 篇，中文）
│   ├── 00-课程概述.md
│   ├── 01-环境安装与后端选择.md
│   ├── 02-第一个Kernel-向量加.md
│   ├── 03-编程模型核心.md
│   ├── 04-GEMM.md
│   ├── 05-RMSNorm归约.md
│   ├── 06-FP8量化.md
│   └── 07-SplitK跨核规约.md
└── examples/          # 官方可运行示例（原始源码，供对照运行）
    ├── example_vecadd.py
    ├── example_gemm.py
    ├── example_rmsnorm.py
    ├── example_per_token_cast_to_fp8.py
    └── example_gemm_splitk.py
```

## 环境要求

- 昇腾 950 NPU + 兼容的 CANN toolkit（含 `bisheng`、CCE-capable `ld.lld`、Ascend runtime）
- torch + torch_npu（`torch.npu.is_available()` 为 True）

安装 TileLang（Linux 默认启用 Ascend）：

```bash
git submodule update --init --recursive
USE_ASCEND=ON USE_CUDA=OFF python -m pip install .
```

## 快速开始

```python
import torch
import torch_npu
import tilelang
import tilelang.ascend.language as T
```

跑官方示例（验证正确性 + 报告性能）：

```bash
python examples/example_vecadd.py --no-bench          # 只验正确性
python examples/example_vecadd.py --mode simd         # SIMD 版
python examples/example_gemm.py --no-bench
python examples/example_rmsnorm.py --no-bench
python examples/example_per_token_cast_to_fp8.py --mode simd
python examples/example_gemm_splitk.py --deterministic
```

## 学习路径

按 docs/ 编号顺序：01 环境 → 02 向量加 → 03 编程模型核心 → 04 GEMM → 05 归约 → 06 FP8 量化 → 07 Split-K。每篇末尾有 ✅ 验证标准。

## 官方来源

- backend guide：https://github.com/tile-ai/tilelang/blob/main/tilelang/ascend/README.md
- 示例：https://github.com/tile-ai/tilelang/tree/main/examples/ascend
- 回归测试：https://github.com/tile-ai/tilelang/tree/main/testing/ascend

## 免责声明

- `examples/` 下为官方原始源码（MIT License），随官方仓库演进，可能更新。
- `docs/` 为作者整理的中文讲解，代码片段为官方源码的摘录/精简版（个别处用 `...` 省略，非完整可运行文件）。
- 作者未在真实昇腾 950 环境实测运行，可运行性依据官方示例自带结果与官方 CI 验证。实际部署请以官方仓库为准。

## License

MIT

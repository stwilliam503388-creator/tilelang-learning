# TileLang 昇腾 950 赋能教程

基于 **TileLang 原生社区**（[tile-ai/tilelang](https://github.com/tile-ai/tilelang)）的**昇腾 950 后端**整理的赋能材料。面向需要在华为昇腾 950 NPU 上用 TileLang 开发高性能算子的工程师。

## 定位

- 全部内容取自原生仓库的两份官方材料：
  - `tilelang/ascend/README.md` —— 昇腾 950 backend guide（唯一系统文档）
  - `examples/ascend/` —— 官方可运行示例
- 昇腾 950 后端于 v0.1.15（#3308）合入原生仓库，v0.1.16 大幅扩展（PTO 后端、VMI、SIMD 等）。

## 版本基线与实机验证状态

| 项 | 本仓库 | 参考项目（入门课件） |
|---|---|---|
| 版本基线 | main @ `436e81cb04b5`（v0.1.16 之后） | v0.1.15 @ `a35f8ddf45eb` |
| 实机验证 | 待验证（未在 950 实测） | v0.1.15 环境 21 passed、FP8 4 passed |

- 本仓库覆盖 v0.1.16 新增的 PTO / `T.SimtVF` / `T.SimdVF` / `T.simd.*` 等特性，这些 API 在 v0.1.15 环境不存在。若读者沿用 v0.1.15，请只读 01 环境 + `lab01.py` + 04 GEMM（这三者只用基础 API，两版本兼容）。
- `lab01.py` 与官方示例均为源码对照材料，尚未在昇腾 950 实机运行，待验证。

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
└── examples/          # 可运行示例：最小入门 + 官方示例 + 配套测试
    ├── lab01.py       # 最小 Cube GEMM（单 block 单 tile，第一课）
    ├── lab02.py       # 最小向量加（Vector 核 SIMT，第二课）
    ├── lab03.py       # GEMM+ReLU 融合（Cube↔Vector 直连，第三课）
    ├── example_*.py   # 官方原始源码（vecadd/gemm/rmsnorm/fp8/splitk）
    └── test_*.py      # 官方配套测试（每个 example 一个）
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

最小入门（三课递进，分别打印 "Lab01/02/03 passed"）：

```bash
python examples/lab01.py   # Cube GEMM
python examples/lab02.py   # Vector 向量加（SIMT）
python examples/lab03.py   # GEMM+ReLU 融合（Cube↔Vector 直连）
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

跑配套测试：

```bash
python -m pytest examples/test_gemm.py -q
```

## 学习路径

按 docs/ 编号顺序学习，每篇末尾有 ✅ 验证标准。

- 主线（第一次学必读）：01 环境 → lab01 Cube GEMM → lab02 Vector 向量加 → lab03 GEMM+ReLU 融合 → 04 GEMM
- 进阶（有需要再看）：02 向量加、03 编程模型核心、05 RMSNorm 归约、06 FP8 量化、07 Split-K

## 官方来源

固定到 commit `436e81cb04b5`（main HEAD，v0.1.16 之后）：

- backend guide：https://github.com/tile-ai/tilelang/blob/436e81cb04b5/tilelang/ascend/README.md
- 示例：https://github.com/tile-ai/tilelang/tree/436e81cb04b5/examples/ascend
- 回归测试：https://github.com/tile-ai/tilelang/tree/436e81cb04b5/testing/ascend

## 免责声明

- `examples/` 下官方示例与测试为原始源码（MIT License），随官方仓库演进，可能更新。
- `docs/` 为作者整理的中文讲解，代码片段为官方源码的摘录/精简版（个别处用 `...` 省略，非完整可运行文件）。
- 作者未在真实昇腾 950 环境实测运行，可运行性依据官方示例自带结果与官方 CI 验证。实际部署请以官方仓库为准。

## License

MIT

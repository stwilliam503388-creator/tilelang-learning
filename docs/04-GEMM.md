---
tags:
  - AI
  - 工程
  - 编译器
  - 昇腾
  - TileLang
---

# 04 · GEMM：persistent + 流水线 + 混合核 epilogue

来源：examples/ascend/example_gemm.py。核心是 `C = X @ W.T`，带 swizzle、软件流水、精度模式、可选的 Vector 核 epilogue。

## 1. 核心代码（精简版，去掉 swizzle 细节）

```python
import torch
import tilelang
import tilelang.ascend.language as T


def gemm(M=8192, K=8192, N=8192, dtype="bfloat16", out_dtype="float32", MIXED=True):
    NUM_BLOCKS = 32
    TILE_M, TILE_N = 256, 256
    TILE_K = 128 if dtype == "float32" else 256
    K_TILES = K // TILE_K
    OUT_TILES = (M // TILE_M) * (N // TILE_N)
    NUM_STAGES = 2

    @T.prim_func
    def main(X: T.Tensor((M, K), dtype), W: T.Tensor((N, K), dtype), C: T.Tensor((M, N), out_dtype)):
        with T.Kernel(NUM_BLOCKS) as bx:
            res = T.alloc_l0c((TILE_M, TILE_N), "float32")       # Cube 累加 buffer
            x_l1 = T.alloc_l1((TILE_M, TILE_K), dtype)           # L1 输入 tile
            w_l1 = T.alloc_l1((TILE_N, TILE_K), dtype)
            temp = T.alloc_shared((TILE_M // 2, TILE_N), out_dtype)  # UB epilogue 中转
            for tile_idx in T.Persistent([OUT_TILES], NUM_BLOCKS, bx):
                m_tile = tile_idx // (N // TILE_N)
                n_tile = tile_idx % (N // TILE_N)
                for kt in T.Pipelined(K_TILES, num_stages=NUM_STAGES):
                    T.copy(X[m_tile * TILE_M:(m_tile + 1) * TILE_M, kt * TILE_K:(kt + 1) * TILE_K], x_l1)
                    T.copy(W[n_tile * TILE_N:(n_tile + 1) * TILE_N, kt * TILE_K:(kt + 1) * TILE_K], w_l1)
                    T.gemm(x_l1, w_l1, res, transpose_B=True, clear_accum=kt == 0)
                if MIXED:
                    T.dual_copy(res, temp)                       # L0C -> UB
                    T.dual_copy(temp, C[m_tile * TILE_M:(m_tile + 1) * TILE_M,
                                        n_tile * TILE_N:(n_tile + 1) * TILE_N])  # UB -> GM
                else:
                    T.copy(res, C[m_tile * TILE_M, n_tile * TILE_N])

    return main
```

运行与验证：

```python
kernel = tilelang.compile(gemm(), out_idx=-1)
a = torch.randn(8192, 8192, device="npu", dtype=torch.bfloat16)
b = torch.randn(8192, 8192, device="npu", dtype=torch.bfloat16)
c = kernel(a, b)
torch.testing.assert_close(c, a.float() @ b.float().T, rtol=1e-2, atol=1e-2)
print("gemm passed")
```

## 2. 关键点讲解

| 语法 | 作用 |
|---|---|
| `T.alloc_l1` | Cube 核 L1，放 X/W 的输入 tile |
| `T.alloc_l0c` | Cube 核 L0C，GEMM 累加结果 buffer |
| `T.gemm(x_l1, w_l1, res, transpose_B=True, clear_accum=kt==0)` | tile 级 GEMM；`transpose_B` 表示 W 存成 `[N,K]`；`clear_accum` 在第一个 K tile 清零累加器 |
| `T.Persistent` | 固定 32 block 循环处理所有输出 tile |
| `T.Pipelined(K_TILES, num_stages=2)` | K 维归约的软件流水，重叠 load 与 matmul |
| `T.dual_copy` | Cube↔Vector 直连搬运（L0C→UB→GM），单 kernel 完成 epilogue |

## 3. 混合核 epilogue（MIXED）

`MIXED=True` 时 epilogue 走 Vector 核（`T.dual_copy` 把结果先搬到 UB）；False 时直接用 Cube 侧 `T.copy` 写回。官方默认：非 FP32 输入且输出非 bfloat16 时自动开启 MIXED（即 BF16/FP8 输入 + FP32 输出会走混合核 epilogue，可在 Vector 核上做 ReLU 等融合操作）。

## 4. 精度模式与特性

官方示例跑 7 种 case，核心组合：

| dtype | out_dtype | 特性 |
|---|---|---|
| float8_e4m3fn | float32 | FP8 输入，tolerance 1e-1 |
| bfloat16 | float32 | 默认，1e-2 |
| float32 | float32 | FP32，1e-3 量级 |
| float32 + hf32 | float32 | `T.set_hf32_mode(hf32)` 选 FP32 输入舍入（nearest_zero/nearest_even） |
| bfloat16 + acc | float32 | `T.set_atomic("add", out_dtype)` 累加到预初始化输出 |

- `T.set_hf32_mode(...)`：FP32 输入时控制 HF32 舍入。
- `T.set_atomic("add", dtype)` / `T.set_atomic_none()`：把结果原子累加到已有 C（store-mode atomics）。

## 5. 关于 swizzle

官方源码含 `aswt_swizzle` macro（anti-swizzle，让相邻 block 访问相邻 L2 行提升命中），初学可先跳过，用上面的线性 `m_tile/n_tile` 映射即可跑通；性能调优时再引入。

✅ 验证标准：跑通 `C = X @ W.T` 且误差 < tolerance；能说出 `T.gemm` 的 `transpose_B`/`clear_accum` 含义；能解释 `T.dual_copy` 为何能让 GEMM 和 epilogue 在单 kernel 完成；知道 MIXED 何时自动开启。

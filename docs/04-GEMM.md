---
tags:
  - AI
  - 工程
  - 编译器
  - 昇腾
  - TileLang
---

# 04 · GEMM：persistent + 流水线 + 混合核 epilogue

> 来源：官方 `examples/ascend/example_gemm.py`。核心是 `C = X @ W.T`，带 swizzle、软件流水、精度模式、可选的 Vector 核 epilogue。版本基线 main @ 436e81cb04b5。代码尚未在昇腾 950 实机验证。

## 1. 完整源码

```python
"""Persistent GEMM with pipelining, swizzling and an optional mixed-core epilogue."""

import torch
import tilelang
import tilelang.ascend.language as T


def gemm(M_DIM=8192, K_DIM=8192, N_DIM=8192, dtype="bfloat16", out_dtype="float32",
         MIXED=None, hf32=None, enable_unit_flag=True, acc=False):
    NUM_BLOCKS = 32
    is_fp32 = dtype == "float32"
    if MIXED is None:
        MIXED = not is_fp32 and out_dtype != "bfloat16"   # 非 FP32 输入且输出非 bf16 时自动开 MIXED
    TILE_M = 256
    TILE_N = 256
    TILE_K = 128 if is_fp32 else 256
    M_TILES = M_DIM // TILE_M
    N_TILES = N_DIM // TILE_N
    K_TILES = K_DIM // TILE_K
    OUT_TILES = M_TILES * N_TILES
    WINDOW = min(4, M_TILES)
    NUM_STAGES = 2
    MAIN_ROW = M_TILES // WINDOW - 1
    TAIL_WIN = M_TILES - MAIN_ROW * WINDOW
    if enable_unit_flag:
        UF_2, UF_3 = 2, 3
    else:
        UF_2, UF_3 = 0, 0

    @T.macro
    def aswt_swizzle(tile_idx):
        m_tile = T.alloc_var("int32")
        n_tile = T.alloc_var("int32")
        row_idx = tile_idx // N_TILES // WINDOW
        if row_idx < MAIN_ROW:
            m_tile = row_idx * WINDOW + tile_idx % WINDOW
            n_tile = tile_idx // WINDOW % N_TILES
        else:
            tail_idx = tile_idx - MAIN_ROW * WINDOW * N_TILES
            m_tile = MAIN_ROW * WINDOW + tail_idx % TAIL_WIN
            n_tile = tail_idx // TAIL_WIN % N_TILES
        if row_idx % 2 != 0:
            n_tile = N_TILES - 1 - n_tile
        return (m_tile, n_tile)

    @T.prim_func
    def main(X: T.Tensor((M_DIM, K_DIM), dtype), W: T.Tensor((N_DIM, K_DIM), dtype),
             C: T.Tensor((M_DIM, N_DIM), out_dtype)):
        with T.Kernel(NUM_BLOCKS) as bx:
            if is_fp32:
                T.set_hf32_mode(hf32)
            res = T.alloc_l0c((TILE_M, TILE_N), "float32")            # Cube 累加 buffer
            x_l1 = T.alloc_l1((TILE_M, TILE_K), dtype)                # L1 输入 tile
            w_l1 = T.alloc_l1((TILE_N, TILE_K), dtype)
            temp = T.alloc_shared((TILE_M // 2, TILE_N), out_dtype)   # UB epilogue 中转
            if acc:
                T.set_atomic("add", out_dtype)
            for tile_idx in T.Persistent([OUT_TILES], NUM_BLOCKS, bx):
                m_tile, n_tile = aswt_swizzle(tile_idx)
                for kt in T.Pipelined(K_TILES, num_stages=NUM_STAGES):
                    T.copy(X[m_tile * TILE_M:(m_tile + 1) * TILE_M, kt * TILE_K:(kt + 1) * TILE_K], x_l1)
                    T.copy(W[n_tile * TILE_N:(n_tile + 1) * TILE_N, kt * TILE_K:(kt + 1) * TILE_K], w_l1)
                    T.gemm(x_l1, w_l1, res, transpose_B=True, clear_accum=kt == 0,
                           unit_flag_ctrl=T.Select(kt == K_TILES - 1, UF_3, UF_2))
                if MIXED:
                    T.dual_copy(res, temp, unit_flag_ctrl=UF_3)        # L0C -> UB
                    T.dual_copy(temp, C[m_tile * TILE_M:(m_tile + 1) * TILE_M,
                                        n_tile * TILE_N:(n_tile + 1) * TILE_N])  # UB -> GM
                else:
                    T.copy(res, C[m_tile * TILE_M, n_tile * TILE_N], unit_flag_ctrl=UF_3)
            if acc:
                T.set_atomic_none()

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

## 2. 参数与分块常量

| 量 | 值 | 含义 |
|---|---|---|
| `NUM_BLOCKS` | 32 | persistent grid 的 block 数 |
| `TILE_M / TILE_N` | 256 / 256 | 输出 tile 的 M/N 尺寸 |
| `TILE_K` | 128(FP32) / 256(其它) | K 维一次搬的尺寸 |
| `M_TILES × N_TILES` | 32 × 32 | 输出被切成 1024 个 tile |
| `K_TILES` | 32(bf16) | K 维归约的 tile 数 |
| `WINDOW` | 4 | swizzle 的窗口（4 个 M tile 一组） |
| `NUM_STAGES` | 2 | K 维流水级数 |

`MIXED` 的自动判定：`not is_fp32 and out_dtype != "bfloat16"`——即 **BF16/FP8 输入 + FP32 输出**时自动走混合核 epilogue（结果搬到 UB 由 Vector 核处理）。

## 3. swizzle：aswt_swizzle 逐行

`aswt_swizzle(tile_idx)` 把线性 tile 索引映射到 `(m_tile, n_tile)`，目的是让**相邻 block 访问不同区域的 L2**，减少 L2 冲突、提升命中。

```python
@T.macro
def aswt_swizzle(tile_idx):
    m_tile = T.alloc_var("int32")   # 声明可写的标量变量
    n_tile = T.alloc_var("int32")
    row_idx = tile_idx // N_TILES // WINDOW
    if row_idx < MAIN_ROW:
        m_tile = row_idx * WINDOW + tile_idx % WINDOW
        n_tile = tile_idx // WINDOW % N_TILES
    else:
        tail_idx = tile_idx - MAIN_ROW * WINDOW * N_TILES
        m_tile = MAIN_ROW * WINDOW + tail_idx % TAIL_WIN
        n_tile = tail_idx // TAIL_WIN % N_TILES
    if row_idx % 2 != 0:
        n_tile = N_TILES - 1 - n_tile
    return (m_tile, n_tile)
```

- `@T.macro`：声明一个**编译期展开的宏**（不是运行时函数），调用处直接内联，`tile_idx` 是编译期表达式。
- `T.alloc_var("int32")`：分配一个可赋值的标量变量（宏里做条件赋值用）。
- 主体：把 `tile_idx` 先按 `N_TILES`（一行 M 有多少个 N tile）、再按 `WINDOW`（4 个 M tile 一组）分层，主行区用第一分支，剩余尾行用第二分支。
- 最后一行：**奇数 `row_idx` 反转 `n_tile`**（`n_tile = N_TILES - 1 - n_tile`），这就是 anti-swizzle 的核心——让相邻 block 的 N 访问方向交替，错开 L2 访问。

初学可跳过 swizzle 细节，用线性映射 `m_tile = tile_idx // N_TILES; n_tile = tile_idx % N_TILES` 也能跑通；性能调优时再引入 swizzle。

## 4. 核心计算与搬运

```python
for tile_idx in T.Persistent([OUT_TILES], NUM_BLOCKS, bx):
    m_tile, n_tile = aswt_swizzle(tile_idx)
    for kt in T.Pipelined(K_TILES, num_stages=NUM_STAGES):
        T.copy(X[...], x_l1)
        T.copy(W[...], w_l1)
        T.gemm(x_l1, w_l1, res, transpose_B=True, clear_accum=kt == 0, unit_flag_ctrl=...)
```

| 语法 | 作用 |
|---|---|
| `T.Persistent([OUT_TILES], NUM_BLOCKS, bx)` | 32 个 block 循环处理 1024 个输出 tile |
| `T.Pipelined(K_TILES, num_stages=2)` | K 维归约的软件流水，重叠 load 与 matmul |
| `T.gemm(x_l1, w_l1, res, transpose_B=True, clear_accum=kt==0)` | tile 级矩阵乘 |
| `transpose_B=True` | W 存成 `[N, K]`（已转置），`C = X @ W.T` |
| `clear_accum=kt==0` | 第一个 K tile 清零累加器，后续累加 |
| `unit_flag_ctrl=T.Select(...)` | 控制 Cube↔Vector 的 flag 同步（UF_2/UF_3） |

## 5. 混合核 epilogue（MIXED）

```python
if MIXED:
    T.dual_copy(res, temp, unit_flag_ctrl=UF_3)     # L0C -> UB
    T.dual_copy(temp, C[...], ...)                  # UB -> GM
else:
    T.copy(res, C[m_tile * TILE_M, n_tile * TILE_N], unit_flag_ctrl=UF_3)
```

- `MIXED=True`：结果先 `T.dual_copy` 到 UB（`temp`），再写回 GM。中间的 UB 停留点让 Vector 核能介入做 ReLU 等融合（本示例只演示搬运，融合见 lab03）。
- `MIXED=False`：直接从 Cube 侧 `T.copy` 写回，省去 UB 中转。

## 6. 精度模式与特性（7 种 case）

官方 `__main__` 跑 7 种组合，核心对应关系：

| dtype | out_dtype | hf32 | acc | tolerance | 说明 |
|---|---|---|---|---|---|
| float8_e4m3fn | float32 | None | False | 1e-1 | FP8 输入 |
| bfloat16 | float32 | None | False | 1e-2 | 默认 |
| float32 | float32 | None | False | 5e-3 | FP32 输入 |
| bfloat16 | bfloat16 | None | False | 1e-2 | BF16 输出（不 MIXED） |
| float32 | float32 | nearest_even | False | 2e-1 | HF32 舍入 |
| bfloat16 | float32 | None | True | 5e-3 | 累加模式 |
| bfloat16 | bfloat16 | None | True | 1e-2 | 累加 + BF16 输出 |

相关 API：

- `T.set_hf32_mode(hf32)`：FP32 输入时控制 HF32 舍入（`None` / `nearest_zero` / `nearest_even`），只在 `is_fp32` 时调用。
- `T.set_atomic("add", out_dtype)` / `T.set_atomic_none()`：开启/关闭 store-mode 原子累加。`acc=True` 时结果累加到预初始化的 C（`kernel(a, b, result)` 三参数调用），否则返回新张量。

## 7. 参考实现与验证

```python
def ref_program(x, w, c=None, out_dtype="float32"):
    out = (x @ w.T).to(torch.bfloat16) if out_dtype == "bfloat16" else x.float() @ w.float().T
    return out if c is None else out + c
```

- 正确性用 `torch.testing.assert_close` 逐元素比较，每个 case 有独立 tolerance（FP8 最松 1e-1，FP32 最紧 5e-3）。
- 性能测试 `do_bench`，TFLOPS = `2 * M * N * K / (latency * 1e9)`。

## ✅ 验证标准

1. 跑通 `C = X @ W.T`，误差 < 对应 tolerance。
2. 说清 `T.gemm` 的 `transpose_B` / `clear_accum` / `unit_flag_ctrl` 三个参数含义。
3. 解释 `T.dual_copy` 为何能让 GEMM 和 epilogue 在单 kernel 完成。
4. 知道 MIXED 何时自动开启（非 FP32 输入且输出非 bf16），以及它与 `T.copy` 直写回的区别。
5. 能描述 swizzle 里 `n_tile = N_TILES - 1 - n_tile` 这一行的作用。

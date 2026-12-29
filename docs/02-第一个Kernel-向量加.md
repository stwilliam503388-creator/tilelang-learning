---
tags:
  - AI
  - 工程
  - 编译器
  - 昇腾
  - TileLang
---

# 02 · 第一个 kernel：向量加（SIMT + SIMD）

> 来源：官方 `examples/ascend/example_vecadd.py`（流水化向量加，同一份逻辑提供 SIMT 和显式 SIMD 两种写法）。版本基线 main @ 436e81cb04b5（v0.1.16 之后）。代码尚未在昇腾 950 实机验证，可运行性依据官方 CI。

## 1. 完整源码

```python
"""Pipelined vector addition using either SIMT or explicit SIMD instructions."""

import argparse

import torch
import tilelang
import tilelang.ascend.language as T
from tilelang.profiler import do_bench


def vector_add(N, mode="simt"):
    num_blocks, num_threads, tile, num_stages = 64, 2048, 8192, 2
    if mode not in ("simt", "simd"):
        raise ValueError("mode must be simt or simd")
    if N <= 0 or N % (tile * num_blocks):
        raise ValueError(f"N must be a positive multiple of {tile * num_blocks}")
    iterations = N // (tile * num_blocks)

    @T.prim_func
    def main(A: T.Tensor((N,), "float32"), B: T.Tensor((N,), "float32"), C: T.Tensor((N,), "float32")):
        with T.Kernel(num_blocks) as bx:
            a = T.alloc_shared((tile,), "float32")
            b = T.alloc_shared((tile,), "float32")
            c = T.alloc_shared((tile,), "float32")
            T.annotate_buffer_versions({a: num_stages, b: num_stages, c: num_stages})
            for step in T.Pipelined(iterations, num_stages=num_stages):
                begin = (step * num_blocks + bx) * tile
                T.copy(A[begin : begin + tile], a)
                T.copy(B[begin : begin + tile], b)
                if mode == "simt":
                    with T.SimtVF(threads=num_threads):
                        for i in T.Parallel(tile):
                            c[i] = a[i] + b[i]
                else:
                    with T.SimdVF():
                        mask = T.simd.pset(32)
                        for i in range(tile // 64):
                            a_reg = T.simd.vld(a[i * 64])
                            b_reg = T.simd.vld(b[i * 64])
                            result = T.simd.vadd(a_reg, b_reg, mask)
                            T.simd.vsts(c[i * 64], result, mask)
                T.copy(c, C[begin : begin + tile])

    return main
```

运行与正确性验证：

```python
n = 2**20
a, b = torch.randn(n, device="npu"), torch.randn(n, device="npu")
for mode in ("simt", "simd"):
    kernel = tilelang.compile(vector_add(n, mode), out_idx=-1)
    torch.testing.assert_close(kernel(a, b), a + b)
    print(f"vecadd ({mode}): correctness passed")
```

## 2. 程序结构：先看整体

`vector_add(N, mode)` 是一个**普通 Python 函数**，它**返回一个 `@T.prim_func`**。这是 TileLang 的核心模式：

1. 外层 Python 函数负责「元编程」——根据 N、mode 计算 tile 尺寸、循环次数等**编译期常量**，然后把这些常量「烘焙」进内核定义。
2. `@T.prim_func` 装饰的函数才是真正的**设备内核**，它的函数体会被编译成昇腾 NPU 上的执行代码。
3. `tilelang.compile(...)` 把 prim_func 编译成可调用的 Python 对象。

所以 `vector_add(2**20, "simt")` 调用时，Python 先执行外层函数拿到 prim_func，再交给 compile。

## 3. 逐段讲解

### 3.1 参数与合法性检查

```python
num_blocks, num_threads, tile, num_stages = 64, 2048, 8192, 2
if mode not in ("simt", "simd"):
    raise ValueError("mode must be simt or simd")
if N <= 0 or N % (tile * num_blocks):
    raise ValueError(f"N must be a positive multiple of {tile * num_blocks}")
iterations = N // (tile * num_blocks)
```

| 量 | 值 | 含义 |
|---|---|---|
| `num_blocks` | 64 | 逻辑 block 数（grid 大小） |
| `num_threads` | 2048 | SIMT 域的线程数 |
| `tile` | 8192 | 每个 block 每次处理的元素数 |
| `num_stages` | 2 | 软件流水级数 |
| `iterations` | N / (8192×64) | 每个 block 需要迭代多少轮 |

约束：`N` 必须是 `tile * num_blocks = 524288` 的整数倍，否则直接抛异常。这是教学示例的简化处理——真实算子要处理任意 N，需要边界掩码（见 05 RMSNorm 的 `T.if_then_else`）。

### 3.2 内核签名

```python
@T.prim_func
def main(A: T.Tensor((N,), "float32"), B: T.Tensor((N,), "float32"), C: T.Tensor((N,), "float32")):
```

- `@T.prim_func`：声明这是一个 TileLang 原语函数（内核入口），等价于 Triton 的 `@triton.jit`。
- `T.Tensor((N,), "float32")`：参数是 shape + dtype。这里的 `(N,)` 是一维形状，`N` 是外层闭包捕获的编译期常量。
- A、B 是输入，C 是输出。三者都在**全局内存（GM）**上。

### 3.3 执行网格与片上缓冲

```python
with T.Kernel(num_blocks) as bx:
    a = T.alloc_shared((tile,), "float32")
    b = T.alloc_shared((tile,), "float32")
    c = T.alloc_shared((tile,), "float32")
```

- `T.Kernel(num_blocks) as bx`：声明 kernel 运行上下文，`bx` 是 block 索引（0 到 num_blocks-1）。昇腾侧只接受**一维 grid**，`num_blocks` 就是 block 总数。
- `T.alloc_shared((tile,), "float32")`：在 **Vector 核的 UB（Unified Buffer，统一缓冲）** 上分配片上缓冲。三个 buffer 各放 8192 个 float32（32 KiB）。

### 3.4 多缓冲标注

```python
T.annotate_buffer_versions({a: num_stages, b: num_stages, c: num_stages})
```

告诉编译器每个 buffer 需要 `num_stages=2` 个版本（两份空间）。这是软件流水的关键：让「第 k 轮的搬运」和「第 k-1 轮的计算」用不同版本的 buffer，从而重叠执行，不用等上一轮算完再搬下一轮。

### 3.5 软件流水循环

```python
for step in T.Pipelined(iterations, num_stages=num_stages):
    begin = (step * num_blocks + bx) * tile
    T.copy(A[begin : begin + tile], a)
    T.copy(B[begin : begin + tile], b)
```

- `T.Pipelined(iterations, num_stages=2)`：软件流水循环。编译器会自动重排「load → compute → store」，让相邻迭代的搬运与计算重叠，隐藏访存延迟。
- `begin = (step * num_blocks + bx) * tile`：数据划分。第 `step` 轮、第 `bx` 个 block 处理从 `begin` 开始的 `tile` 个元素。64 个 block 并行处理不同段，每 block 循环 `iterations` 轮，共同覆盖全部 N 个元素。
- `T.copy(A[begin:begin+tile], a)`：**全局内存 → UB** 的数据搬运。`T.copy` 是显式 DMA 语义，编译器降级为昇腾的搬运指令。切片语法 `A[begin:begin+tile]` 表示源区间。

### 3.6 SIMT 分支

```python
if mode == "simt":
    with T.SimtVF(threads=num_threads):
        for i in T.Parallel(tile):
            c[i] = a[i] + b[i]
```

- `T.SimtVF(threads=2048)`：进入 **SIMT 计算域**，显式指定 2048 个线程。
- `T.Parallel(tile)`：把 `tile=8192` 次循环迭代**分布到 2048 个线程**上，每个线程处理 4 个元素。编译器负责线程映射和跨线程 barrier 插入。
- 这是 Developer 模式的推荐写法：写标量代码，编译器处理并行化。

### 3.7 SIMD 分支

```python
else:
    with T.SimdVF():
        mask = T.simd.pset(32)
        for i in range(tile // 64):
            a_reg = T.simd.vld(a[i * 64])
            b_reg = T.simd.vld(b[i * 64])
            result = T.simd.vadd(a_reg, b_reg, mask)
            T.simd.vsts(c[i * 64], result, mask)
```

- `T.SimdVF()`：进入 **SIMD 计算域**（不写线程数，用向量指令直接控制）。
- `T.simd.pset(32)`：构造一个全 1 的 **谓词 mask**（32 个元素），用于向量运算的激活位。
- `T.simd.vld(a[i*64])`：向量 load，一次读 64 个 float32。
- `T.simd.vadd(a_reg, b_reg, mask)`：向量加法。
- `T.simd.vsts(c[i*64], result, mask)`：向量 store，写回 64 个元素。
- 每次循环处理 64 个元素（`tile // 64` 次循环），直接控制向量寄存器，是 Expert 模式的底层写法。

### 3.8 写回

```python
T.copy(c, C[begin : begin + tile])
```

计算完成后，把 UB 里的结果 `c` 搬回全局内存 `C`。一个完整迭代 = **load → compute → store**。

## 4. SIMT vs SIMD：何时用哪个

| 维度 | SIMT（`T.SimtVF` + `T.Parallel`） | SIMD（`T.SimdVF` + `T.simd.*`） |
|---|---|---|
| 抽象层级 | 高，写标量代码 | 低，写向量指令 |
| 线程/向量控制 | 编译器映射线程 | 手动控制向量寄存器 |
| 可移植性 | 好（跨架构） | 差（贴昇腾硬件） |
| 性能上限 | 一般 | 极致 |
| 适用 | 大多数算子，快速开发 | 性能关键路径，需要精细控制 |

关键结论（backend guide 原文）：**自动调度接管任务顺序与依赖，但不等于把任意 `T.Parallel` 代码自动张量化成 SIMD 指令**。也就是说，想用 SIMD 加速，必须像上面那样显式写 `T.simd.*`；写 `T.Parallel` 只会得到 SIMT 线程级并行，不会自动变成向量指令。

## 5. 编译与性能测试

```python
kernel = tilelang.compile(vector_add(N, mode), out_idx=-1)
```

- `out_idx=-1`：告诉编译器「输出是**最后一个参数 C**，作为函数返回值」。所以 `kernel(a, b)` 直接返回结果张量。
- 官方性能测试用 `do_bench`（msprof 后端）：

```python
latency = do_bench(lambda: kernel(a, b), backend="msprof", _n_warmup=30, _n_repeat=10)
num_bytes = 3 * N * a.element_size()   # 两个输入读 + 一个输出写
bandwidth = num_bytes / (latency * 1e6)   # GB/s
```

带宽 = 总字节数（A 读 + B 读 + C 写 = 3×N×4）÷ 延迟。向量加是典型的**访存受限（memory-bound）**算子，衡量指标是带宽而非算力。

## ✅ 验证标准

1. 跑通后 `kernel(a, b)` 与 `a+b` 逐元素相等（SIMT 和 SIMD 两版都过）。
2. 能把同一份向量加分别用 `T.SimtVF`+`T.Parallel` 和 `T.SimdVF`+`T.simd.*` 各写一遍，并说清差异。
3. 能解释 `T.annotate_buffer_versions` 和 `T.Pipelined(num_stages=2)` 如何配合实现软件流水。
4. 能说出 `begin = (step * num_blocks + bx) * tile` 里每一项的物理含义。

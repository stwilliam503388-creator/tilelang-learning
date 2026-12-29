---
tags:
  - AI
  - 工程
  - 编译器
  - 昇腾
  - TileLang
---

# 02 · 第一个 kernel：向量加（SIMT + SIMD）

来源：examples/ascend/example_vecadd.py（流水化向量加，SIMT 或显式 SIMD 两种写法）。

## 1. 完整代码

```python
import torch
import tilelang
import tilelang.ascend.language as T
from tilelang.profiler import do_bench


def vector_add(N, mode="simt"):
    num_blocks, num_threads, tile, num_stages = 64, 2048, 8192, 2
    if N <= 0 or N % (tile * num_blocks):
        raise ValueError(f"N must be a positive multiple of {tile * num_blocks}")
    iterations = N // (tile * num_blocks)

    @T.prim_func
    def main(A: T.Tensor((N,), "float32"), B: T.Tensor((N,), "float32"), C: T.Tensor((N,), "float32")):
        with T.Kernel(num_blocks) as bx:
            a = T.alloc_shared((tile,), "float32")   # UB 片上 buffer
            b = T.alloc_shared((tile,), "float32")
            c = T.alloc_shared((tile,), "float32")
            T.annotate_buffer_versions({a: num_stages, b: num_stages, c: num_stages})  # 多缓冲
            for step in T.Pipelined(iterations, num_stages=num_stages):
                begin = (step * num_blocks + bx) * tile
                T.copy(A[begin : begin + tile], a)   # GM -> UB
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
                T.copy(c, C[begin : begin + tile])   # UB -> GM

    return main
```

运行：

```python
n = 2**20
a, b = torch.randn(n, device="npu"), torch.randn(n, device="npu")
kernel = tilelang.compile(vector_add(n, "simt"), out_idx=-1)
torch.testing.assert_close(kernel(a, b), a + b)
print("vecadd (simt): correctness passed")
```

## 2. 逐段讲解

| 语法 | 含义 |
|---|---|
| `@T.prim_func` | 声明一个 TileLang 原语函数（kernel 入口），类似 Triton 的 `@triton.jit` |
| `T.Tensor((N,), "float32")` | 参数签名：shape + dtype |
| `T.Kernel(num_blocks) as bx` | 声明 kernel 运行上下文，创建 tile block 与逻辑核的绑定；`bx` 是 block 索引 |
| `T.alloc_shared((tile,), dtype)` | 在 Vector 核的 UB（Unified Buffer）上分配片上 buffer |
| `T.annotate_buffer_versions({a: 2, ...})` | 声明 buffer 的版本数（多缓冲），配合流水线 |
| `T.Pipelined(iterations, num_stages=2)` | 软件流水：重叠 load 与 compute，`num_stages` 是流水级数 |
| `T.copy(src, dst)` | 显式数据搬运（GM↔UB），编译器降级为 DMA |
| `T.SimtVF(threads=...)` | SIMT 计算域，指定线程数；`T.Parallel` 把循环迭代分布到线程 |
| `T.SimdVF()` | SIMD 计算域，用 `T.simd.*` 显式向量指令 |
| `T.simd.vld / vadd / vsts` | SIMD 向量 load / add / store |
| `T.simd.pset(32)` | 构造全 1 的谓词 mask（32 元素） |

## 3. SIMT vs SIMD 关键区别

- SIMT：写标量代码 + `T.Parallel`，编译器负责线程映射和 barrier 插入。这是 Developer 模式的推荐写法，跨架构可移植。
- SIMD：显式 `T.simd.*` 指令 + mask，直接控制向量寄存器（每次 64 元素 = 2 个 32 元素向量）。这是 Expert 模式，贴近硬件底层。

后端 guide 明确指出：**自动调度接管任务顺序与依赖，但不等于把任意 `T.Parallel` 代码自动张量化成 SIMD 指令**。要 SIMD 加速就得显式用 `T.simd.*`。

## 4. 性能测试

```python
from tilelang.profiler import do_bench
kernel = tilelang.compile(vector_add(2**30, "simt"), out_idx=-1)
a, b = torch.randn(2**30, device="npu"), torch.randn(2**30, device="npu")
latency = do_bench(lambda: kernel(a, b), backend="msprof", _n_warmup=30, _n_repeat=10)
bandwidth = 3 * (2**30) * 4 / (latency * 1e6)   # 两读一写，GB/s
```

✅ 验证标准：跑通后 `kernel(a, b)` 与 `a+b` 逐元素相等；能把同一份向量加分别用 SIMT 和 SIMD 各写一遍并说清差异。

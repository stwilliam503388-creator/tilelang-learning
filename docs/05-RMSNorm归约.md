---
tags:
  - AI
  - 工程
  - 编译器
  - 昇腾
  - TileLang
---

# 05 · 归约算子：RMSNorm

来源：examples/ascend/example_rmsnorm.py。演示 fragment（寄存器）、reducer 归约三件套、rsqrt、权重寄存器驻留、多缓冲。

RMSNorm 数学：`y = x * rsqrt(mean(x^2) + eps) * w`，`rstd = rsqrt(mean(x^2) + eps)`。

## 1. 核心代码（精简版）

```python
import torch
import tilelang
import tilelang.ascend.language as T


def rms_norm_fwd(batch, d, dtype="float32"):
    N_CORES = 64
    TILE = tilelang.next_power_of_2(d)   # fragment 需要 2 的幂 padding
    threads = 256 if TILE > 4096 else 128
    iterations = batch // N_CORES        # 每核处理一行
    N = batch * d

    @T.prim_func
    def main(
        X: T.Tensor((N,), dtype), Y: T.Tensor((N,), dtype),
        W: T.Tensor((d,), dtype), RSTD: T.Tensor((batch,), "float32"), eps: T.float32
    ):
        with T.Kernel(N_CORES) as core_id:
            w_ub = T.alloc_shared((d,), dtype)              # 权重驻留 UB
            x_ub = T.alloc_shared(d, "float32")
            T.copy(W[:d], w_ub[:d])
            for t in T.Pipelined(iterations, num_stages=2):
                row_id = t * N_CORES + core_id
                base = row_id * d
                T.copy(X[base:base + d], x_ub)
                with T.SimtVF(threads=threads):
                    x_frag = T.alloc_fragment((TILE,), "float32")   # 寄存器 fragment
                    for i in T.Parallel(TILE, coalesced_width=T.int32(1)):
                        x_frag[i] = T.if_then_else(i < d, x_ub[i], T.float32(0))
                    sum_sq = T.alloc_reducer((), "float32", op="sum")
                    T.reducer_init(sum_sq)
                    for i in T.Parallel(TILE, coalesced_width=T.int32(1)):
                        if i < d:
                            T.reducer_update(sum_sq, x_frag[i] * x_frag[i])
                    sum_result = T.alloc_fragment((), "float32")
                    T.finalize_reducer(sum_sq, sum_result)
                    rstd = T.rsqrt(sum_result / d + eps)
                    for i in T.Parallel(TILE, coalesced_width=T.int32(1)):
                        if i < d:
                            x_ub[i] = x_frag[i] * rstd * w_ub[i]     # 复用 x_ub 当输出
                    T.copy(rstd, RSTD[row_id:row_id + 1])
                T.copy(x_ub, Y[base:base + d])

    return main
```

运行与验证：

```python
batch, d, eps = 128, 4096, 1e-6
x, weight = torch.randn(batch, d, device="npu"), torch.randn(d, device="npu")
kernel = tilelang.compile(rms_norm_fwd(batch, d), out_idx=[1, 3])   # 输出 Y 和 RSTD
y, rstd = kernel(x.flatten(), weight, eps)
ref_rstd = torch.rsqrt(x.square().mean(-1) + eps)
ref_y = x.float() * ref_rstd.unsqueeze(-1) * weight.float().unsqueeze(0)
torch.testing.assert_close(y.reshape(batch, d), ref_y, rtol=1e-4, atol=1e-4)
torch.testing.assert_close(rstd, ref_rstd, rtol=1e-5, atol=1e-5)
print("rmsnorm passed")
```

## 2. 关键点讲解

| 语法 | 作用 |
|---|---|
| `T.alloc_fragment((TILE,), dtype)` | 分配寄存器 fragment（2 的幂 padding） |
| `T.Parallel(..., coalesced_width=T.int32(1))` | 控制并行循环的 coalesced 宽度 |
| `T.if_then_else(cond, a, b)` | TIR 三元表达式，用于越界 padding 填 0 |
| `T.alloc_reducer((), "float32", op="sum")` | 声明归约器（跨线程求和） |
| `T.reducer_init` / `T.reducer_update` / `T.finalize_reducer` | 归约三件套：初始化 → 累加 → 落结果 |
| `T.rsqrt` | 倒数平方根（标量内建） |
| `T.reshape(RSTD, (iterations, N_CORES))` | 重塑视图，用于批量写 RSTD |

## 3. 归约三件套（核心范式）

昇腾 950 上跨线程归约的标准写法：

```python
sum_sq = T.alloc_reducer((rows,), "float32", op="sum")
T.reducer_init(sum_sq)                          # 1. 初始化
for r, i in T.Parallel(rows, TILE, coalesced_width=T.int32(1)):
    T.reducer_update(sum_sq[r], x_frag[r, i] * x_frag[r, i])   # 2. 每个线程累加自己的部分
sum_result = T.alloc_fragment((rows,), "float32")
T.finalize_reducer(sum_sq, sum_result)          # 3. 归约结果落到 fragment
```

## 4. 为什么 fragment 要 2 的幂

fragment 是寄存器级存储，需要 power-of-two padding 才能做 SIMT 分布；而 DMA tile（`T.copy` 的 `x_ub`）保持紧凑。所以代码里 `TILE = next_power_of_2(d)`，但 `T.copy` 只搬 `d` 个元素。

## 5. 内存优化细节（官方源码体现）

- `w_ub` 权重只 load 一次，整个 kernel 复用（寄存器/UB 驻留）。
- 多缓冲：`T.annotate_buffer_versions({x_ub: 2, ...})` 配合 `num_stages=2` 流水。
- 行分组（rows>1）：相邻行批量搬，摊薄 VF launch 和 RSTD 小写入的开销。

✅ 验证标准：输出 Y 与 PyTorch RMSNorm 误差 < 1e-4，RSTD < 1e-5；能默写归约三件套；能解释为何 fragment 要 2 的幂而 DMA tile 不用。

---
tags:
  - AI
  - 工程
  - 编译器
  - 昇腾
  - TileLang
---

# 05 · 归约算子：RMSNorm

> 来源：官方 `examples/ascend/example_rmsnorm.py`。演示 fragment（寄存器）、reducer 归约三件套、rsqrt、权重寄存器驻留、多缓冲、行分组。版本基线 main @ 436e81cb04b5。代码尚未在昇腾 950 实机验证。

RMSNorm 数学：`y = x * rsqrt(mean(x^2) + eps) * w`，其中 `rstd = rsqrt(mean(x^2) + eps)` 是逐行标量。

## 1. 完整源码

```python
"""High-level SIMT RMSNorm with pipelined row tiles and register-resident weights."""

import torch
import tilelang
import tilelang.ascend.language as T


def rms_norm_fwd(batch, d, dtype="float32"):
    if batch <= 0 or batch % 64 or d <= 0:
        raise ValueError("RMSNorm expects a positive batch divisible by 64 and d > 0")
    N_CORES = 64
    TILE = tilelang.next_power_of_2(d)        # fragment 需要 2 的幂 padding
    ub_budget = 208 * 1024                     # SIMT 可用的 216 KiB UB，留 8 KiB 给 reduction scratch/RSTD
    rows = 4
    while rows > 1 and (batch % (N_CORES * rows) or (2 * rows + 1) * d * 4 > ub_budget):
        rows //= 2
    reuse_input = (3 * rows + 1) * d * 4 > ub_budget
    if rows == 1:
        threads = 256 if TILE > 4096 else 128
    else:
        threads = 256 if rows == 4 else 512
    threads = min(threads, TILE)               # 线程域保持在单行内
    iterations = batch // (N_CORES * rows)
    bulk_rstd = iterations <= 128              # 大批量时限制 RSTD 缓存
    rstd_tiles = iterations if bulk_rstd else 1
    N = batch * d

    @T.prim_func
    def main(X: T.Tensor((N,), dtype), Y: T.Tensor((N,), dtype), W: T.Tensor((d,), dtype),
             RSTD: T.Tensor((batch,), "float32"), eps: T.float32):
        with T.Kernel(N_CORES) as core_id:
            w_ub = T.alloc_shared((d,), dtype)                    # 权重驻留 UB
            x_ub = T.alloc_shared(rows * d, "float32")            # 输入 tile（紧凑，非 2 的幂）
            y_ub = T.alloc_shared(rows * d, "float32")
            z_rstd_ub = T.alloc_shared((rstd_tiles, 8), "float32")
            rstd_view = T.reshape(RSTD, (iterations, N_CORES * rows))
            T.annotate_buffer_versions({x_ub: 2, y_ub: 1, z_rstd_ub: 1 if bulk_rstd else 2})
            T.copy(W[:d], w_ub[:d])
            for t in T.Pipelined(iterations, num_stages=2):
                row_id = (t * N_CORES + core_id) * rows
                base = row_id * d
                slot = t if bulk_rstd else 0
                T.copy(X[base:base + rows * d], x_ub)
                with T.SimtVF(threads=threads):
                    x_frag = T.alloc_fragment((rows, TILE), "float32")   # 寄存器 fragment，2 的幂
                    for r, i in T.Parallel(rows, TILE, coalesced_width=T.int32(1)):
                        x_frag[r, i] = T.if_then_else(i < d, x_ub[r * d + i], T.float32(0))
                    sum_sq = T.alloc_reducer((rows,), "float32", op="sum")
                    T.reducer_init(sum_sq)
                    for r, i in T.Parallel(rows, TILE, coalesced_width=T.int32(1)):
                        if i < d:
                            T.reducer_update(sum_sq[r], x_frag[r, i] * x_frag[r, i])
                    sum_result = T.alloc_fragment((rows,), "float32")
                    T.finalize_reducer(sum_sq, sum_result)
                    for r in T.Parallel(rows):
                        sum_result[r] = T.rsqrt(sum_result[r] / d + eps)
                    w_frag = T.alloc_fragment((TILE,), "float32")
                    for i in T.Parallel(TILE, coalesced_width=T.int32(1)):
                        w_frag[i] = T.if_then_else(i < d, w_ub[i], T.float32(0))
                    for r, i in T.Parallel(rows, TILE, coalesced_width=T.int32(1)):
                        if i < d:
                            if reuse_input:
                                x_ub[r * d + i] = x_frag[r, i] * sum_result[r] * w_frag[i]
                            else:
                                y_ub[r * d + i] = x_frag[r, i] * sum_result[r] * w_frag[i]
                    T.copy(sum_result, z_rstd_ub[slot, :rows])
                if reuse_input:
                    T.copy(x_ub, Y[base:base + rows * d])
                else:
                    T.copy(y_ub, Y[base:base + rows * d])
                if not bulk_rstd:
                    T.copy(z_rstd_ub[0, :rows], RSTD[row_id:row_id + rows])
            if bulk_rstd:
                T.copy(z_rstd_ub[:, :rows], rstd_view[:, core_id * rows:(core_id + 1) * rows])

    return main
```

运行与验证：

```python
batch, d, eps = 128, 4096, 1e-6
x, weight = torch.randn(batch, d, device="npu"), torch.randn(d, device="npu")
kernel = tilelang.compile(rms_norm_fwd(batch, d), out_idx=[1, 3])   # 输出 Y(下标1) 和 RSTD(下标3)
y, rstd = kernel(x.flatten(), weight, eps)
ref_rstd = torch.rsqrt(x.square().mean(-1) + eps)
ref_y = x.float() * ref_rstd.unsqueeze(-1) * weight.float().unsqueeze(0)
torch.testing.assert_close(y.reshape(batch, d), ref_y, rtol=1e-4, atol=1e-4)
torch.testing.assert_close(rstd, ref_rstd, rtol=1e-5, atol=1e-5)
print("rmsnorm passed")
```

## 2. 为什么 fragment 要 2 的幂，而 DMA tile 不用

这是本课最核心的一个设计点：

- `x_frag` 是**寄存器级 fragment**，用 `T.alloc_fragment((rows, TILE), ...)` 分配，`TILE = tilelang.next_power_of_2(d)`。fragment 需要 power-of-two padding 才能正确做 SIMT 线程分布（每个线程拥有固定数量的寄存器 lane）。
- `x_ub` 是 **UB 缓冲**，用 `T.alloc_shared(rows * d, ...)` 分配，保持**紧凑**的 `d`（非 2 的幂）。因为 `T.copy` 的 DMA tile 不需要 padding，紧凑尺寸省片上内存。

所以同一份数据有两份表示：DMA 侧紧凑（`x_ub`），计算侧 2 的幂（`x_frag`），中间用 `T.if_then_else(i < d, x_ub[r*d+i], 0)` 做越界填 0 的转换。

## 3. 行分组与内存预算（rows 的确定）

```python
ub_budget = 208 * 1024
rows = 4
while rows > 1 and (batch % (N_CORES * rows) or (2 * rows + 1) * d * 4 > ub_budget):
    rows //= 2
reuse_input = (3 * rows + 1) * d * 4 > ub_budget
```

- 目标：把相邻的 `rows` 行批量处理，摊薄 VF launch 和 RSTD 小写入的开销。
- 约束：`batch` 必须能被 `N_CORES * rows` 整除；且 `(2*rows+1)*d*4`（输入 tile + RSTD 的字节）不能超过 `ub_budget`（208 KiB，预留 8 KiB 给 reduction scratch/RSTD）。
- `reuse_input`：当 `3*rows+1` 个 buffer 超出预算时，复用 `x_ub` 当输出（少分配一个 `y_ub`）。

## 4. 归约三件套（跨线程求和的核心范式）

```python
sum_sq = T.alloc_reducer((rows,), "float32", op="sum")   # 声明归约器
T.reducer_init(sum_sq)                                    # 1. 初始化
for r, i in T.Parallel(rows, TILE, coalesced_width=T.int32(1)):
    if i < d:
        T.reducer_update(sum_sq[r], x_frag[r, i] * x_frag[r, i])  # 2. 每个线程累加自己负责的部分
sum_result = T.alloc_fragment((rows,), "float32")
T.finalize_reducer(sum_sq, sum_result)                    # 3. 归约结果落到 fragment
```

| 步骤 | API | 作用 |
|---|---|---|
| 声明 | `T.alloc_reducer((rows,), "float32", op="sum")` | 声明跨线程求和归约器 |
| 初始化 | `T.reducer_init(sum_sq)` | 清零 |
| 累加 | `T.reducer_update(sum_sq[r], val)` | 每个线程累加自己计算的 `x^2` |
| 落结果 | `T.finalize_reducer(sum_sq, sum_result)` | 跨线程归约，结果落到 fragment |

之后 `sum_result[r] = T.rsqrt(sum_result[r] / d + eps)` 算出逐行 rstd。

## 5. 权重寄存器驻留（w_frag）

```python
w_frag = T.alloc_fragment((TILE,), "float32")
for i in T.Parallel(TILE, coalesced_width=T.int32(1)):
    w_frag[i] = T.if_then_else(i < d, w_ub[i], T.float32(0))
```

权重 `W` 先搬到 `w_ub`（UB，只搬一次，整个 kernel 复用），再在每次计算时读进寄存器 fragment `w_frag`（2 的幂 padding）。这样权重在片上驻留，避免反复从 GM 读。

## 6. RSTD 的批量写回（bulk_rstd）

- `bulk_rstd = iterations <= 128`：当迭代次数不多时，把 RSTD 先累积到 `z_rstd_ub`（UB 缓存），最后一次性 `T.copy` 写回；大批量时改为每次迭代单独写（限制 UB 缓存）。
- `rstd_view = T.reshape(RSTD, (iterations, N_CORES * rows))`：把一维 RSTD 重塑成二维视图，配合批量写回。

## 7. 逐段讲解速查

| 语法 | 作用 |
|---|---|
| `T.alloc_fragment((rows, TILE), dtype)` | 分配寄存器 fragment（2 的幂 padding） |
| `T.Parallel(..., coalesced_width=T.int32(1))` | 并行循环，`coalesced_width` 控制合并宽度 |
| `T.if_then_else(cond, a, b)` | TIR 三元表达式，越界 padding 填 0 |
| `T.alloc_reducer` + `T.reducer_init/update` + `T.finalize_reducer` | 归约三件套 |
| `T.rsqrt(x)` | 倒数平方根 |
| `T.reshape(tensor, shape)` | 重塑视图（批量写 RSTD 用） |
| `T.annotate_buffer_versions(...)` | 多缓冲（配合 `num_stages=2` 流水） |
| `out_idx=[1, 3]` | 声明多个输出参数（Y 下标 1，RSTD 下标 3） |

## ✅ 验证标准

1. 输出 Y 与 PyTorch RMSNorm 误差 < 1e-4，RSTD < 1e-5。
2. 能默写归约三件套（alloc_reducer / reducer_init / reducer_update / finalize_reducer）。
3. 解释为何 fragment 要 2 的幂（`TILE = next_power_of_2(d)`）而 DMA tile 保持紧凑 `d`。
4. 说出 `rows` 分组和 `reuse_input` 判定的目的（摊薄开销 + 控制 UB 预算）。

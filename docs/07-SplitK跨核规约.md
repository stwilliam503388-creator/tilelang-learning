---
tags:
  - AI
  - 工程
  - 编译器
  - 昇腾
  - TileLang
---

# 07 · Split-K：跨核规约（原子 / 确定性）

> 来源：官方 `examples/ascend/example_gemm_splitk.py`。把 K 维切成 split_k 份，每份在独立核算 partial，再跨核归约。演示 `T.PerCoreTask`、跨核同步、原子累加、确定性规约。版本基线 main @ 436e81cb04b5。代码尚未在昇腾 950 实机验证。

## 1. 核心思路：为什么 split-K

普通 GEMM 里，K 维归约在**单个 block 内**串行完成（`T.Pipelined` 循环 K tile）。当 M×N 的输出 tile 太少、block 并行度不足时，可以把 K 维也切开分给多个 block 并行，最后再归约——这就是 **split-K**。

- `NUM_BLOCKS = 16`，`split_k = 4`，分成 `NUM_GROUPS = NUM_BLOCKS / split_k = 4` 组。
- `split_id = bx % split_k`：组内第几个 partial（0~3）。
- `group_id = bx // split_k`：第几组（0~3）。
- 每组 4 个核各自算 K 的四分之一，最后把 4 份 partial 归约到同一个输出 tile。

## 2. 完整核心代码

```python
import torch
import tilelang
import tilelang.ascend.language as T


def gemm_splitk(M_DIM=8192, K_DIM=8192, N_DIM=8192, split_k=4, deterministic=False):
    NUM_BLOCKS = 16
    TILE_M, TILE_N, TILE_K = 256, 256, 256
    NUM_GROUPS = NUM_BLOCKS // split_k
    K_TILES = K_DIM // TILE_K
    K_TILES_PER_SPLIT = K_TILES // split_k          # 每个 partial 负责的 K tile 数
    M_TILES, N_TILES = M_DIM // TILE_M, N_DIM // TILE_N
    TILES_PER_GROUP = (M_TILES * N_TILES) // NUM_GROUPS
    INTER_CORE_FLAG = 0
    # aswt_swizzle 宏（与 04 GEMM 相同，映射 tile 到 m_tile/n_tile，略）

    @T.prim_func
    def main(X: T.Tensor((M_DIM, K_DIM), "bfloat16"), W: T.Tensor((N_DIM, K_DIM), "bfloat16"),
             C: T.Tensor((M_DIM, N_DIM), "float32")):
        with T.Kernel(NUM_BLOCKS) as bx:
            split_id = bx % split_k
            group_id = bx // split_k
            x_l1 = T.alloc_l1((TILE_M, TILE_K), "bfloat16")
            w_l1 = T.alloc_l1((TILE_N, TILE_K), "bfloat16")
            res = T.alloc_l0c((TILE_M, TILE_N), "float32")
            if split_id != 0:
                T.set_atomic("add", "float32")       # 非 0 段用原子累加
            for out_tile in T.Serial(TILES_PER_GROUP):
                m_tile, n_tile = aswt_swizzle(group_id * TILES_PER_GROUP + out_tile)
                for local_kt in T.Pipelined(K_TILES_PER_SPLIT, num_stages=2):
                    kt = split_id * K_TILES_PER_SPLIT + local_kt
                    T.copy(X[m_tile * TILE_M:(m_tile + 1) * TILE_M, kt * TILE_K:(kt + 1) * TILE_K], x_l1)
                    T.copy(W[n_tile * TILE_N:(n_tile + 1) * TILE_N, kt * TILE_K:(kt + 1) * TILE_K], w_l1)
                    T.gemm(x_l1, w_l1, res, transpose_B=True, clear_accum=local_kt == 0)
                if deterministic:
                    with T.PerCoreTask():
                        for store_split in T.Serial(split_k):
                            if split_id == store_split:
                                T.copy(res, C[m_tile * TILE_M, n_tile * TILE_N])
                            T.ascend_sync_inter_arrive("PIPE_FIX", INTER_CORE_FLAG)
                            T.ascend_sync_inter_wait("PIPE_FIX", INTER_CORE_FLAG)
                else:
                    with T.PerCoreTask():
                        if split_id == 0:
                            T.copy(res, C[m_tile * TILE_M, n_tile * TILE_N])
                        T.ascend_sync_inter_arrive("PIPE_FIX", INTER_CORE_FLAG)
                        T.ascend_sync_inter_wait("PIPE_FIX", INTER_CORE_FLAG)
                        if split_id != 0:
                            T.copy(res, C[m_tile * TILE_M, n_tile * TILE_N])
            if split_id != 0:
                T.set_atomic_none()

    return main
```

## 3. 关键点逐段讲解

| 语法 | 作用 |
|---|---|
| `split_id = bx % split_k` | 组内第几个 partial |
| `group_id = bx // split_k` | 第几组 |
| `kt = split_id * K_TILES_PER_SPLIT + local_kt` | 每个 partial 负责 K 的**不重叠**一段 |
| `T.Serial(n)` | 顺序循环（不做流水，与 `T.Pipelined` 对应） |
| `T.PerCoreTask()` | 标记逐核任务块，**所有物理核都参与**这段，跨核 barrier 要求每 worker group 处理相同数量的输出 tile |
| `T.ascend_sync_inter_arrive("PIPE_FIX", flag)` | 跨核同步：本核到达信号 |
| `T.ascend_sync_inter_wait("PIPE_FIX", flag)` | 跨核同步：等待其它核信号 |
| `T.set_atomic("add", dtype)` / `T.set_atomic_none()` | 开启/关闭 store-mode 原子累加 |

## 4. 两种跨核规约模式（核心区别）

### 4.1 原子规约（默认，非 deterministic）

```python
with T.PerCoreTask():
    if split_id == 0:
        T.copy(res, C[...])          # split 0 先发布结果（覆盖写）
    T.ascend_sync_inter_arrive(...)  # 同步
    T.ascend_sync_inter_wait(...)
    if split_id != 0:
        T.copy(res, C[...])          # 其余核原子累加（因为前面 set_atomic("add")）
```

- 流程：split 0 先写 C，barrier 同步，其余核用**原子加**把 partial 累加进去。
- 优点：快（只需一轮同步）。
- 缺点：累加**顺序不定**，浮点加法的结合顺序不同，两次运行结果可能有微小差异（非 bit 级一致）。

### 4.2 确定性规约（--deterministic）

```python
with T.PerCoreTask():
    for store_split in T.Serial(split_k):          # 有序循环 0..split_k-1
        if split_id == store_split:
            T.copy(res, C[...])                     # 轮到谁谁写
        T.ascend_sync_inter_arrive(...)
        T.ascend_sync_inter_wait(...)
```

- 流程：split_k 轮有序归约，每轮只有 `split_id == store_split` 的核写 C，其余核等待。第 0 轮 split 0 覆盖写，之后每轮用原子加（顺序固定）。
- 优点：**累加顺序固定**，两次运行 bit 级一致（可复现，利于调试和确定性要求高的场景）。
- 缺点：需要 split_k 轮同步，略慢。

## 5. 确定性验证

```python
kernel = tilelang.compile(gemm_splitk(M=512, K=4096, N=512, split_k=8, deterministic=True), out_idx=-1)
r1 = kernel(x, w)
r2 = kernel(x, w)
torch.testing.assert_close(r1, ref_program(x, w), rtol=1e-2, atol=1e-2)
torch.testing.assert_close(r1, r2, rtol=0, atol=0)   # 确定性：bit 级一致
```

- `ref_program` 是 `(x @ w.T)` 的参考实现（累加到预初始化 C 时也支持）。
- 决定性验证的硬标准：`rtol=0, atol=0`——两次运行结果完全相同。

## 6. 与自动同步的关系（重要）

backend guide 说「同步：无（按顺序写即可）」，指的是**核内**（Cube/Vector 之间）依赖由 AutoSchedule 自动推断并插入 flag。而 split-K 的**跨核（block 之间）**归约必须显式写 `T.ascend_sync_inter_arrive/wait`——这是 Expert 模式的典型场景：只有需要底层跨核控制时才手写同步。

一句话区分：**核内同步自动，跨核同步手写**。

## 7. swizzle 的复用

`aswt_swizzle` 宏与 04 GEMM 完全相同（把线性 tile 映射到 `(m_tile, n_tile)`，奇数行反转 N 方向），这里用 `group_id * TILES_PER_GROUP + out_tile` 定位每组负责的 tile 范围。初学可把 swizzle 替换成线性映射，不影响正确性。

## ✅ 验证标准

1. 跑通 split-K GEMM，误差 < 1e-2。
2. `--deterministic` 下两次运行 `rtol=0, atol=0`（bit 级一致）。
3. 解释 atomic 和 deterministic 两种规约的流程差异，以及各自优缺点。
4. 区分「核内同步自动」vs「跨核同步手写（`T.ascend_sync_inter_*`）」。

## 下一步（进阶，读官方源码）

- `deepgemm/`：L0 staging、量化、复杂 epilogue、L2 cache 策略
- `flash_attention/`：注意力 kernel
- `flashmla/`：FlashMLA
- `T.annotate_host_mapped_buffers` 零拷贝、`T.annotate_buffer_addresses` 精确片上地址放置（见 v0.1.16 release notes）

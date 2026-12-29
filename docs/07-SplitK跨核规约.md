---
tags:
  - AI
  - 工程
  - 编译器
  - 昇腾
  - TileLang
---

# 07 · Split-K：跨核规约（原子 / 确定性）

来源：examples/ascend/example_gemm_splitk.py。把 K 维切成 split_k 份，每份在独立核算 partial，再跨核归约。演示 `T.PerCoreTask`、跨核同步、原子累加、确定性规约。

## 1. 核心思路

- `NUM_BLOCKS=16` 个 block，`split_k=4`，分成 `NUM_GROUPS = NUM_BLOCKS / split_k = 4` 组。
- `split_id = bx % split_k`（组内第几个 partial），`group_id = bx // split_k`（第几组）。
- 每组 `split_k` 个核各自算 K 的一段，最后归约到同一输出 tile。

## 2. 核心代码（精简版）

```python
import torch
import tilelang
import tilelang.ascend.language as T


def gemm_splitk(M=8192, K=8192, N=8192, split_k=4, deterministic=False):
    NUM_BLOCKS = 16
    TILE_M, TILE_N, TILE_K = 256, 256, 256
    NUM_GROUPS = NUM_BLOCKS // split_k
    K_TILES_PER_SPLIT = (K // TILE_K) // split_k
    INTER_CORE_FLAG = 0

    @T.prim_func
    def main(X: T.Tensor((M, K), "bfloat16"), W: T.Tensor((N, K), "bfloat16"), C: T.Tensor((M, N), "float32")):
        with T.Kernel(NUM_BLOCKS) as bx:
            split_id = bx % split_k
            group_id = bx // split_k
            x_l1 = T.alloc_l1((TILE_M, TILE_K), "bfloat16")
            w_l1 = T.alloc_l1((TILE_N, TILE_K), "bfloat16")
            res = T.alloc_l0c((TILE_M, TILE_N), "float32")
            if split_id != 0:
                T.set_atomic("add", "float32")      # 非 0 段用原子累加
            for out_tile in T.Serial(TILES_PER_GROUP):
                for local_kt in T.Pipelined(K_TILES_PER_SPLIT, num_stages=2):
                    kt = split_id * K_TILES_PER_SPLIT + local_kt
                    T.copy(X[..., kt * TILE_K:(kt + 1) * TILE_K], x_l1)
                    T.copy(W[..., kt * TILE_K:(kt + 1) * TILE_K], w_l1)
                    T.gemm(x_l1, w_l1, res, transpose_B=True, clear_accum=local_kt == 0)
                if deterministic:
                    # 有序规约：每个核按序参与每一 phase
                    with T.PerCoreTask():
                        for store_split in T.Serial(split_k):
                            if split_id == store_split:
                                T.copy(res, C[...])
                            T.ascend_sync_inter_arrive("PIPE_FIX", INTER_CORE_FLAG)
                            T.ascend_sync_inter_wait("PIPE_FIX", INTER_CORE_FLAG)
                else:
                    # 原子规约：先发布 split 0，其余核原子加 partial
                    with T.PerCoreTask():
                        if split_id == 0:
                            T.copy(res, C[...])
                        T.ascend_sync_inter_arrive("PIPE_FIX", INTER_CORE_FLAG)
                        T.ascend_sync_inter_wait("PIPE_FIX", INTER_CORE_FLAG)
                        if split_id != 0:
                            T.copy(res, C[...])
            if split_id != 0:
                T.set_atomic_none()

    return main
```

## 3. 关键点讲解

| 语法 | 作用 |
|---|---|
| `split_id = bx % split_k`, `group_id = bx // split_k` | 用 block 索引划分 partial 段和组 |
| `T.Serial(n)` | 顺序循环（与 `T.Pipelined` 对应，不做流水） |
| `T.PerCoreTask()` | 标记逐核任务块，所有物理核都参与这段（跨核 barrier 要求每 worker group 处理相同数量的输出 tile） |
| `T.ascend_sync_inter_arrive("PIPE_FIX", flag)` | 跨核同步：到达信号 |
| `T.ascend_sync_inter_wait("PIPE_FIX", flag)` | 跨核同步：等待信号 |
| `T.set_atomic("add", dtype)` / `T.set_atomic_none()` | 开启/关闭 store-mode 原子累加 |

## 4. 两种跨核规约模式

1. **原子（默认）**：split 0 先发布结果，其余核 `T.set_atomic("add")` 后原子加自己的 partial。快，但累加顺序不定。
2. **确定性（`--deterministic`）**：`T.PerCoreTask` + 有序 `T.Serial(split_k)` 循环，每个核按 `store_split` 顺序依次写，结果与执行顺序无关，两次运行 bit 级一致。

验证确定性：

```python
kernel = tilelang.compile(gemm_splitk(512, 4096, 512, 8, deterministic=True), out_idx=-1)
r1 = kernel(x, w)
r2 = kernel(x, w)
torch.testing.assert_close(r1, ref_program(x, w), rtol=1e-2, atol=1e-2)
torch.testing.assert_close(r1, r2, rtol=0, atol=0)   # 确定性：bit 级一致
```

## 5. 与自动同步的关系

后端 guide 说「同步：无（按顺序写即可）」，指的是**核内**（Cube/Vector 之间）依赖由 AutoSchedule 自动推断插 flag。而 split-K 的**跨核**归约需要显式 `T.ascend_sync_inter_arrive/wait`——这是 Expert 模式的典型场景，需要底层控制时才写。

✅ 验证标准：跑通 split-K GEMM 且误差 < 1e-2；`--deterministic` 下两次运行 bit 级一致；能解释 atomic 和 deterministic 两种规约的顺序差异；知道 `T.ascend_sync_inter_*` 是核间同步，而核内同步是自动的。

## 下一步（进阶，读官方源码）

- `deepgemm/`：L0 staging、量化、复杂 epilogue、L2 cache 策略
- `flash_attention/`：注意力 kernel
- `flashmla/`：FlashMLA
- `T.annotate_host_mapped_buffers` 零拷贝、`T.annotate_buffer_addresses` 精确片上地址放置（见 v0.1.16 release notes）

# lab03.py — Cube GEMM + Vector ReLU 融合（单 kernel）
#
# 教学第三课：C = relu(A @ B.T)，单 kernel 内完成 GEMM + epilogue。
# 用 T.dual_copy 实现 Cube↔Vector 直连（L0C -> UB -> GM），ReLU 在 Vector 核上做，
# 无需单独的 epilogue kernel launch——这是昇腾 950 的差异化亮点。
#
# 来源：对齐官方 backend guide（tilelang/ascend/README.md）的 gemm_relu 示例（v0.1.16），
#       去掉 T.const 动态 shape 与 L2 cache 提示，固定为常量。
# 实机验证状态：尚未在昇腾 950 实机运行（见仓库 README 验证状态）。

import torch
import torch_npu
import tilelang
import tilelang.ascend.language as T

M, N, K = 256, 7168, 2048
block_M, block_N, block_K = 256, 224, 128
num_blocks = 32
n_tiles = N // block_N


@T.prim_func
def gemm_relu(
    A: T.Tensor((M, K), "bfloat16"),
    B: T.Tensor((N, K), "bfloat16"),
    C: T.Tensor((M, N), "float32"),
):
    with T.Kernel(num_blocks) as bx:
        a_l1 = T.alloc_l1((block_M, block_K), "bfloat16")   # Cube 核 L1
        b_l1 = T.alloc_l1((block_N, block_K), "bfloat16")
        acc = T.alloc_l0c((block_M, block_N), "float32")    # Cube 累加器 L0C
        c_ub = T.alloc_shared((block_M // 2, block_N), "float32")  # Vector 核 UB
        for tile in T.Persistent([(M // block_M) * n_tiles], num_blocks, bx):
            m = tile // n_tiles * block_M
            n = tile % n_tiles * block_N
            for k in T.Pipelined(K // block_K, num_stages=2):
                T.copy(A[m, k * block_K], a_l1)
                T.copy(B[n, k * block_K], b_l1)
                T.gemm(a_l1, b_l1, acc, transpose_B=True, clear_accum=(k == 0))
            T.dual_copy(acc, c_ub)                           # L0C -> UB（Cube↔Vector 直连）
            with T.SimtVF(threads=128):
                for i, j in T.Parallel(block_M // 2, block_N):
                    c_ub[i, j] = T.max(c_ub[i, j], 0)        # ReLU epilogue
            T.dual_copy(c_ub, C[m:m + block_M, n:n + block_N])  # UB -> GM


assert torch.npu.is_available()
kernel = tilelang.compile(gemm_relu, target="ascend", out_idx=-1)
torch.manual_seed(0)
a = torch.randn(M, K, device="npu", dtype=torch.bfloat16)
b = torch.randn(N, K, device="npu", dtype=torch.bfloat16)
c = kernel(a, b)
torch.npu.synchronize()

torch.testing.assert_close(c, torch.relu(a.float() @ b.float().T), rtol=1e-2, atol=1e-2)
print("Lab03 passed")
print(kernel.get_kernel_source())

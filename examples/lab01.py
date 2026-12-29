# lab01.py — 最小可运行 Cube GEMM（单 block 单 tile）
#
# 教学第一课：C = A @ B.T，M=N=K=128，A/B 为 bfloat16，累加与输出为 float32。
# 单一逻辑 block，整个输入覆盖一个 tile，不涉及 persistent / 流水 / 跨核。
#
# 来源：作者入门课件 lab01.py（基于 tile-ai/tilelang v0.1.15 教学脚本）。
# 所用 API（T.Kernel / T.alloc_l1 / T.alloc_l0c / T.gemm / T.copy）在 v0.1.16 保持兼容。
# 实机验证状态：本脚本为教学简化版，尚未在昇腾 950 实机运行（见仓库 README 验证状态）。

import torch
import torch_npu
import tilelang
import tilelang.ascend.language as T

M = N = K = 128


@T.prim_func
def cube_gemm(
    A: T.Tensor((M, K), "bfloat16"),
    B: T.Tensor((N, K), "bfloat16"),
    C: T.Tensor((M, N), "float32"),
):
    with T.Kernel(1):
        a_l1 = T.alloc_l1((M, K), "bfloat16")      # 输入 A 的 L1 缓冲
        b_l1 = T.alloc_l1((N, K), "bfloat16")      # 输入 B 的 L1 缓冲
        acc = T.alloc_l0c((M, N), "float32")       # Cube 累加器 L0C
        T.copy(A[0:M, 0:K], a_l1)                  # GM -> L1
        T.copy(B[0:N, 0:K], b_l1)
        T.gemm(a_l1, b_l1, acc, transpose_B=True, clear_accum=True)
        T.copy(acc, C[0, 0])                       # L0C -> GM


assert torch.npu.is_available()
kernel = tilelang.compile(cube_gemm, target="ascend", out_idx=-1)
torch.manual_seed(0)
a = torch.randn(M, K).to(torch.bfloat16)
b = torch.randn(N, K).to(torch.bfloat16)
c = kernel(a.npu(), b.npu())
torch.npu.synchronize()

ref = a.float() @ b.float().T
torch.testing.assert_close(c.cpu(), ref, rtol=1e-2, atol=1e-2)
print("Lab01 passed")
print(kernel.get_kernel_source())

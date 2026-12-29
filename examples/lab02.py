# lab02.py — 最小可运行向量加（Vector 核 SIMT）
#
# 教学第二课：C = A + B，覆盖 Vector 核 UB + SIMT 编程域。
# lab01 只覆盖 Cube 核（L1/L0C/gemm），本课补齐 Vector 侧——昇腾 950 是 Cube+Vector 双核。
#
# 来源：对齐官方 example_vecadd.py 的 SIMT 分支（v0.1.16），去掉了流水/多缓冲，保留最小骨架。
# 实机验证状态：尚未在昇腾 950 实机运行（见仓库 README 验证状态）。

import torch
import torch_npu
import tilelang
import tilelang.ascend.language as T

N = 8192
num_blocks, tile, threads = 32, 256, 128


@T.prim_func
def vec_add(
    A: T.Tensor((N,), "float32"),
    B: T.Tensor((N,), "float32"),
    C: T.Tensor((N,), "float32"),
):
    with T.Kernel(num_blocks) as bx:
        a = T.alloc_shared((tile,), "float32")   # Vector 核 UB 片上缓冲
        b = T.alloc_shared((tile,), "float32")
        c = T.alloc_shared((tile,), "float32")
        begin = bx * tile
        T.copy(A[begin:begin + tile], a)          # GM -> UB
        T.copy(B[begin:begin + tile], b)
        with T.SimtVF(threads=threads):           # Vector 核 SIMT 域
            for i in T.Parallel(tile):
                c[i] = a[i] + b[i]
        T.copy(c, C[begin:begin + tile])          # UB -> GM


assert torch.npu.is_available()
kernel = tilelang.compile(vec_add, target="ascend", out_idx=-1)
torch.manual_seed(0)
a = torch.randn(N, device="npu")
b = torch.randn(N, device="npu")
c = kernel(a, b)
torch.npu.synchronize()

torch.testing.assert_close(c, a + b, rtol=1e-5, atol=1e-5)
print("Lab02 passed")
print(kernel.get_kernel_source())

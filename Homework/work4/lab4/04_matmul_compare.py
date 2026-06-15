"""
04_matmul_compare.py
--------------------
Tile-based matrix multiplication: a Triton kernel vs torch.matmul,
both on the same Ascend NPU.

About the comparison:
- 'torch.matmul' on Ascend dispatches to the CANN library, which targets
  Ascend's Cube Core (the matrix engine) with hand-tuned kernels.
  This is comparable to using cuBLAS on NVIDIA -- a strong baseline.
- The Triton kernel below is a straightforward tiled implementation.

The point is NOT to beat the vendor library. The point is:
  * The same Triton matmul source runs on NVIDIA and on Ascend.
  * For non-standard ops where no library exists, Triton gives you a
    productivity-friendly path to write your own kernel.

This file is also the BASELINE for tomorrow's performance-tuning lab,
where we will progressively optimize this matmul for Ascend.
"""
import time
import torch
# import torch_npu  # noqa: F401
import triton
import triton.language as tl


@triton.jit
def matmul_kernel_grouped_3d(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_SIZE: tl.constexpr,  # Group size (e.g., 2, 4, 8)
):
    # Get 3D program IDs
    group_m = tl.program_id(2)         # Group ID in M direction
    group_n = tl.program_id(1)         # Group ID in N direction
    intra_group_id = tl.program_id(0)  # ID within group

    # Decode intra-group row and column
    intra_m = intra_group_id // GROUP_SIZE
    intra_n = intra_group_id % GROUP_SIZE

    # Compute actual block coordinates
    pid_m = group_m * GROUP_SIZE + intra_m
    pid_n = group_n * GROUP_SIZE + intra_n

    # Bounds check
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    if pid_m >= num_pid_m or pid_n >= num_pid_n:
        return

    # Block row/col offsets
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = a_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn)

    # Accumulator
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    # K-dimension loop
        # compute tile product
    for k in range(0, K, BLOCK_K):
        mask_a = (offs_m[:, None] < M) & (offs_k[None, :] < K - k)
        mask_b = (offs_k[:, None] < K - k) & (offs_n[None, :] < N)

        # # Load and accumulate product
        a_block = tl.load(a_ptrs, mask=mask_a, other=0.0)
        b_block = tl.load(b_ptrs, mask=mask_b, other=0.0)
        acc += tl.dot(a_block, b_block)

        # renew a_ptrs, b_ptrs to next tile
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    # Store result
    c_ptrs = c_ptr + (offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn)
    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptrs, acc, mask=c_mask)


def matmul_grouped(a: torch.Tensor, b: torch.Tensor,
                   BLOCK_M: int = 64, BLOCK_N: int = 64, BLOCK_K: int = 32,
                   GROUP_SIZE: int = 4) -> torch.Tensor:
    """
    Matrix multiplication with grouped execution order.
    Uses 3D grid to ensure consecutive blocks in the same group.
    """
    M, K = a.shape
    K2, N = b.shape
    assert K == K2

    c = torch.empty((M, N), dtype=torch.float32, device=a.device)

    # Number of blocks
    num_pid_m = triton.cdiv(M, BLOCK_M)
    num_pid_n = triton.cdiv(N, BLOCK_N)

    # Number of groups
    num_groups_m = (num_pid_m + GROUP_SIZE - 1) // GROUP_SIZE
    num_groups_n = (num_pid_n + GROUP_SIZE - 1) // GROUP_SIZE
    programs_per_group = GROUP_SIZE * GROUP_SIZE

    # 3D grid: (programs_per_group, num_groups_n, num_groups_m)
    # blocks in a group run consecutively
    grid = (programs_per_group, num_groups_n, num_groups_m)

    matmul_kernel_grouped_3d[grid](
        a, b, c, M, N, K,
        a.stride(0), a.stride(1),
        b.stride(0), b.stride(1),
        c.stride(0), c.stride(1),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        GROUP_SIZE=GROUP_SIZE
    )

    return c



@triton.jit
def matmul_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """
    Compute one BLOCK_M x BLOCK_N tile of C = A @ B.

    A is (M, K), B is (K, N), C is (M, N), all row-major float32.
    Each program is identified by a 2D program id (pid_m, pid_n) and
    computes C[pid_m*BLOCK_M : (pid_m+1)*BLOCK_M,
              pid_n*BLOCK_N : (pid_n+1)*BLOCK_N].

    The K dimension is reduced inside the kernel by looping over
    BLOCK_K-sized chunks and accumulating into a register-resident tile.

    TODO ------------------------------------------------------------------
    Two things to fill in:

      (1) Initialize the accumulator tile.
          Shape (BLOCK_M, BLOCK_N), dtype float32, all zeros.
          API: tl.zeros(shape, dtype=tl.float32)

      (2) Inside the K loop, load one (BLOCK_M x BLOCK_K) tile of A and one
          (BLOCK_K x BLOCK_N) tile of B, then accumulate their product.
          - Load with a mask to handle K not divisible by BLOCK_K.
          - Use other=0.0 so masked-out positions contribute 0.0 to the dot.
          - API: tl.dot(a, b) does the BLOCK_M x BLOCK_K @ BLOCK_K x BLOCK_N
            tile-matmul in one instruction.
    -----------------------------------------------------------------------
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    # Row/col offsets for this output tile (and column offsets for K stepping)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    # Pointer base for A's first tile and B's first tile.
    a_ptrs = a_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn)

    # >>> YOUR CODE HERE >>>

    # Initialize the accumulator tile.
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    # compute tile product
    for k in range(0, K, BLOCK_K):
        mask_a = (offs_m[:, None] < M) & (offs_k[None, :] < K - k)
        mask_b = (offs_k[:, None] < K - k) & (offs_n[None, :] < N)

        # # Load and accumulate product
        a_block = tl.load(a_ptrs, mask=mask_a, other=0.0)
        b_block = tl.load(b_ptrs, mask=mask_b, other=0.0)
        acc += tl.dot(a_block, b_block)

        # renew a_ptrs, b_ptrs to next tile
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    # <<< END OF YOUR CODE <<<

    # Store the output tile with a mask for boundary tiles.
    c_ptrs = c_ptr + (offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn)
    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptrs, acc, mask=c_mask)


def matmul_triton(a: torch.Tensor, b: torch.Tensor,
                  BLOCK_M: int = 64, BLOCK_N: int = 64, BLOCK_K: int = 32) -> torch.Tensor:
    """Host-side launcher. BLOCK sizes are tunable."""
    M, K = a.shape
    K2, N = b.shape
    assert K == K2, "inner dims must match"
    c = torch.empty((M, N), dtype=torch.float32, device=a.device)

    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    matmul_kernel[grid](
        a, b, c,
        M, N, K,
        a.stride(0), a.stride(1),
        b.stride(0), b.stride(1),
        c.stride(0), c.stride(1),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K
    )
    return c


def benchmark(fn, *args, warmup=5, iters=20, **kwargs):
    for _ in range(warmup):
        fn(*args, **kwargs)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        fn(*args, **kwargs)
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / iters * 1000


def benchmark_triton_block_configs():
    # Table header
    print(f"{'MxKxN/BLOCK_(M,N,K)':<18}", end="")
    shapes = [(256, 256, 256), (512, 512, 512), (1024, 1024, 1024)]
    block_configs = [(32, 32, 32), (64, 64, 32), (128, 128, 32), (64, 64, 64), (128, 64, 64)]

    for BM, BN, BK in block_configs:
        print(f" ({BM},{BN},{BK})", end="")
    print()
    # Separator
    print("-" * (18 + 15 * len(block_configs)))

    for M, K, N in shapes:
        a = torch.randn(M, K, dtype=torch.float32, device="cuda")
        b = torch.randn(K, N, dtype=torch.float32, device="cuda")

        print(f"{M}x{K}x{N:<12}", end="")

        for BM, BN, BK in block_configs:
            if BM > M or BN > N or BK > K:
                print(f" {'N/A':>12}", end="")
                continue

            # Benchmark
            t_triton = benchmark(matmul_triton, a, b, BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK)

            print(f" {t_triton:>11.4f}", end="")
        print()

def benchmark_triton_order():
    torch.manual_seed(0)
    print(f"{'Shape (MxKxN)':<22} {'Triton matmul (ms)':<20} {'Triton matmul group order (ms)':<22} {'speedup':<12}")
    print("-" * 80)

    for M, K, N in [(256, 256, 256), (512, 512, 512), (1024, 1024, 1024)]:
        a = torch.randn(M, K, dtype=torch.float32, device="cuda")
        b = torch.randn(K, N, dtype=torch.float32, device="cuda")

        t_triton = benchmark(matmul_triton, a, b)
        t_triton_grouped = benchmark(matmul_grouped, a, b)
        speedup = t_triton / t_triton_grouped if t_triton_grouped > 0 else float("inf")

        shape_str = f"{M} x {K} x {N}"
        print(f"{shape_str:<22} {t_triton:<20.4f} {t_triton_grouped:<22.4f} {speedup:<12.2e}")




def main():
    torch.manual_seed(0)
    print(f"{'Shape (MxKxN)':<22} {'torch.matmul (ms)':<20} {'Triton matmul (ms)':<22} {'Max diff':<12}")
    print("-" * 80)

    for M, K, N in [(256, 256, 256), (512, 512, 512), (1024, 1024, 1024)]:
        a = torch.randn(M, K, dtype=torch.float32, device="cuda")
        b = torch.randn(K, N, dtype=torch.float32, device="cuda")

        c_torch = a @ b
        c_triton = matmul_triton(a, b)
        max_diff = (c_torch - c_triton).abs().max().item()

        t_torch = benchmark(torch.matmul, a, b)
        t_triton = benchmark(matmul_triton, a, b)

        shape_str = f"{M} x {K} x {N}"
        print(f"{shape_str:<22} {t_torch:<20.4f} {t_triton:<22.4f} {max_diff:<12.2e}")

    print()
    print("Discussion:")
    # print(" - torch.matmul on Ascend uses CANN's hand-tuned Cube Core operators")
    print("   (similar role to cuBLAS on NVIDIA). It is a strong baseline.")
    print(" - Our Triton kernel is a straightforward tiled implementation;")
    print("   it does NOT yet exploit several Ascend-specific optimizations.")
    print(" - Tomorrow we will progressively tune this kernel for Ascend.")

    # ----- Try-it-yourself -------------------------------------------------
    # 1. Try (BLOCK_M, BLOCK_N, BLOCK_K) = (128, 128, 32). Faster?
    # 2. Try (32, 32, 32). Slower? Why?
    # 3. Reasoning question: why might increasing BLOCK_K help arithmetic
    #    intensity? Why might it stop helping past some point?
    # -----------------------------------------------------------------------



if __name__ == "__main__":
    # main()

    # # Benchmark Triton matmul with different block sizes and matrix shapes
    # benchmark_triton_block_configs()

    # Benchmark Triton matmul with vs without group order.
    benchmark_triton_order()


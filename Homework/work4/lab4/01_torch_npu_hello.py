"""
01_torch_cuda_hello.py
---------------------
PyTorch "hello world" on the Ascend cuda.

If you have written PyTorch code for an NVIDIA GPU before, the only changes
you need to make for Ascend are:

    import torch_cuda               # <-- register cuda backend (do this once)
    x = x.cuda()                    # instead of  x.cuda()
    x = torch.randn(.., device='cuda')  # instead of  device='cuda'

Everything else -- model definition, training loop, autograd -- is identical.

In this exercise you will port a small CUDA-style snippet to cuda. There is
exactly ONE small thing to fill in.
"""
import time
import torch
# import torch_cuda  # noqa: F401 -- this import registers 'cuda' as a device


def matmul_on_device(M: int, K: int, N: int, dtype=torch.float32):
    """
    Run a (M, K) @ (K, N) dtype matmul on the cuda and time it.

    TODO ------------------------------------------------------------------
    Below is a CUDA-style version of this routine. Port it to Ascend cuda.

    Original (CUDA) version:

        device = "cuda" if torch.cuda.is_available() else "cpu"
        A = torch.randn(M, K, dtype=torch.float32, device=device)
        B = torch.randn(K, N, dtype=torch.float32, device=device)
        _ = A @ B                       # warm-up
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(50):
            C = A @ B
        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - start) / 50 * 1000
        return C, elapsed_ms

    Your task: change the four 'cuda' references to make this run on cuda.
    Hint: the API is mirror-symmetric -- 'cuda' becomes 'cuda' everywhere.
    -----------------------------------------------------------------------
    """
    # >>> YOUR CODE HERE >>>
    device = "cuda" if torch.cuda.is_available() else "cpu"
    A = torch.randn(M, K, dtype=dtype, device=device)
    B = torch.randn(K, N, dtype=dtype, device=device)
    _ = A @ B                       # warm-up
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(50):
        C = A @ B
    torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - start) / 50 * 1000
    return C, elapsed_ms

    # <<< END OF YOUR CODE <<<


def main():
    print(f"cuda available: {torch.cuda.is_available()}")
    print(f"Number of cuda devices: {torch.cuda.device_count()}")
    print()

    M = K = N = 1024
    C_cuda, elapsed_ms = matmul_on_device(M, K, N)
    print(f"Matmul {M}x{K} @ {K}x{N}: {elapsed_ms:.3f} ms / iter on cuda")

    # Cross-check against CPU
    torch.manual_seed(0)
    A_cpu = torch.randn(M, K, dtype=torch.float32)
    B_cpu = torch.randn(K, N, dtype=torch.float32)
    C_cpu = A_cpu @ B_cpu
    # Note: A and B inside matmul_on_device are different random tensors,
    # so we only sanity-check shape and dtype here, not values.
    assert C_cuda.shape == (M, N), f"expected ({M},{N}), got {tuple(C_cuda.shape)}"
    assert C_cuda.dtype == torch.float32
    print(f"Output shape and dtype correct.")

    # ----- Try-it-yourself -------------------------------------------------
    # 1. Add a bias vector of length N and compute  D = (A @ B) + bias.
    #    Verify the result against a CPU computation.

    # compute D result on cpu
    bias_cpu = torch.randn(N, dtype=torch.float32)
    D_cpu = C_cpu + bias_cpu

    # compute D result on cuda
    A_cuda = A_cpu.cuda()
    B_cuda = B_cpu.cuda()
    bias_cuda = bias_cpu.cuda()
    D_cuda = (A_cuda @ B_cuda) + bias_cuda

    torch.cuda.synchronize()
    assert torch.allclose(D_cuda.cpu(), D_cpu, atol=1e-4)
    print("result correct.")

    # 2. Switch to dtype=torch.float16 and re-time. How much faster is it?
    # -----------------------------------------------------------------------
    C_cuda, elapsed_ms_f32 = matmul_on_device(M, K, N, dtype=torch.float32)
    C_cuda, elapsed_ms_f16 = matmul_on_device(M, K, N, dtype=torch.float16)

    time_delta = elapsed_ms_f32 - elapsed_ms_f16
    print(f"Matmul {M}x{K} @ {K}x{N} float16 faster than float32: {elapsed_ms:.3f} ms / iter on cuda")

if __name__ == "__main__":
    main()

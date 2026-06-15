"""
fused_add_rms_norm.py
---------------------
Fused residual addition and RMSNorm kernel for Ascend cuda.
Combines two operations into a single kernel to eliminate intermediate HBM access.
"""
import time
import torch
# import torch_cuda  # noqa: F401
import triton
import triton.language as tl


@triton.jit
def fused_add_rmsnorm_kernel(
    x_ptr, residual_ptr, weight_ptr, output_ptr,
    M, N,
    x_row_stride, residual_row_stride, output_row_stride,
    eps: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    USE_BFLOAT16: tl.constexpr,
):
    """
    One program per row. Computes: residual = x + residual, then RMSNorm.
    All intermediate values stay in registers / on-chip cache.
    """
    row_idx = tl.program_id(0)

    # Column offsets for this row
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < N

    # Pointers to row starts
    x_row_ptr = x_ptr + row_idx * x_row_stride
    residual_row_ptr = residual_ptr + row_idx * residual_row_stride
    output_row_ptr = output_ptr + row_idx * output_row_stride

    # Load x and residual for this row
    x_row_ptrs = x_row_ptr + col_offsets
    residual_row_ptrs = residual_row_ptr + col_offsets

    x_vals = tl.load(x_row_ptrs, mask=mask, other=0.0)
    residual_vals = tl.load(residual_row_ptrs, mask=mask, other=0.0)

    # Cast to float32 for accurate accumulation if using bfloat16
    if USE_BFLOAT16:
        x_vals = tl.cast(x_vals, tl.float32)
        residual_vals = tl.cast(residual_vals, tl.float32)

    # In-place residual update (r_i = x_i + r_i)
    updated_residual = x_vals + residual_vals

    # Compute reciprocal RMS for this row
    # sum(r^2)
    r_sq = updated_residual * updated_residual
    sum_r_sq = tl.sum(r_sq, axis=0)
    mean_sq = sum_r_sq / N
    inv_rms = tl.rsqrt(mean_sq + eps)

    # Normalize and apply weight
    normalized = updated_residual * inv_rms

    # Load weight
    weight_vals = tl.load(weight_ptr + col_offsets, mask=mask, other=1.0)
    if USE_BFLOAT16:
        weight_vals = tl.cast(weight_vals, tl.float32)

    # Apply weight
    output_vals = normalized * weight_vals

    # Cast back to bfloat16 if needed
    if USE_BFLOAT16:
        updated_residual = tl.cast(updated_residual, tl.bfloat16)
        output_vals = tl.cast(output_vals, tl.bfloat16)

    # Store results
    tl.store(residual_row_ptrs, updated_residual, mask=mask)
    tl.store(output_row_ptr + col_offsets, output_vals, mask=mask)


def fused_add_rms_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Fused residual addition and RMSNorm.

    Args:
        x: Current sublayer output, shape [M, N]
        residual: Residual stream, shape [M, N] (will be updated in-place)
        weight: Learnable scaling parameter, shape [N]
        eps: Small constant for numerical stability

    Returns:
        y: RMSNorm output, shape [M, N]
        residual: Updated residual stream, shape [M, N]
    """
    M, N = x.shape
    assert residual.shape == (M, N), f"residual shape {residual.shape} != {(M, N)}"
    assert weight.shape == (N,), f"weight shape {weight.shape} != ({N},)"

    # Allocate output tensor
    y = torch.empty_like(x)

    # Choose block size
    BLOCK_SIZE = triton.next_power_of_2(N)

    USE_BFLOAT16 = x.dtype == torch.bfloat16

    # Launch one program per row
    grid = (M,)

    fused_add_rmsnorm_kernel[grid](
        x, residual, weight, y,
        M, N,
        x.stride(0), residual.stride(0), y.stride(0),
        eps=eps,
        BLOCK_SIZE=BLOCK_SIZE,
        USE_BFLOAT16=USE_BFLOAT16,
    )

    return y, residual


def reference_fused_add_rms_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    PyTorch reference implementation for correctness verification.
    """
    residual = x + residual
    rms = torch.sqrt((residual ** 2).mean(dim=-1, keepdim=True) + eps)
    y = (residual / rms) * weight
    return y, residual


def benchmark(fn, *args, warmup=10, iters=100, **kwargs):
    """Return mean execution time in milliseconds."""
    for _ in range(warmup):
        fn(*args, **kwargs)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        fn(*args, **kwargs)
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / iters * 1000


def verify_correctness(dtype=torch.float32):
    """Test fused kernel against PyTorch reference."""
    print(f"\n{'='*60}")
    dtype_name = "float32" if dtype == torch.float32 else "float16"
    print(f"Correctness Verification ({dtype_name})")
    print(f"{'='*60}")
    print(f"{'Test':<12} {'M':<6} {'N':<8} {'Max diff (y)':<16} {'Max diff (residual)':<20}")
    print("-" * 70)

    test_cases = [
        ("Basic", 16, 4096),
        ("Large N", 4, 8192),
        ("Unaligned", 8, 1000),
        ("Single row", 1, 4096),
    ]

    eps = 1e-6
    all_passed = True

    for name, M, N in test_cases:
        torch.manual_seed(0)
        x = torch.randn(M, N, dtype=dtype, device="cuda")
        residual = torch.randn(M, N, dtype=dtype, device="cuda")
        weight = torch.randn(N, dtype=dtype, device="cuda")

        # Run reference
        y_ref, residual_ref = reference_fused_add_rms_norm(
            x, residual, weight, eps
        )

        # Run fused kernel on cuda
        y_fused, residual_fused = fused_add_rms_norm(x, residual, weight, eps)

        # Compute max absolute differences
        y_diff = torch.max(torch.abs(y_fused - y_ref)).item()
        residual_diff = torch.max(torch.abs(residual_fused - residual_ref)).item()

        # Check against tolerance
        tol = 2e-5 if dtype == torch.float32 else 2e-4
        passed = y_diff < tol and residual_diff < tol
        status = "✓" if passed else "✗"
        all_passed = all_passed and passed

        print(f"{name:<12} {M:<6} {N:<8} {y_diff:<16.4e} {residual_diff:<20.4e} {status}")

    print(f"\nOverall: {'PASSED' if all_passed else 'FAILED'}")
    return all_passed


def benchmark_performance(dtype=torch.float32):
    """Benchmark fused kernel against separate operations."""
    print(f"\n{'='*60}")
    dtype_name = "float32" if dtype == torch.float32 else "float16"
    print(f"Correctness Verification ({dtype_name})")
    print(f"{'='*60}")
    print(f"{'M x N':<18} {'Separate (ms)':<16} {'Fused (ms)':<14} {'Speedup':<12}")
    print("-" * 60)

    test_shapes = [
        (16, 4096),
        (32, 4096),
        (64, 4096),
        (4, 8192),
        (8, 8192),
        (8, 1000),
    ]

    eps = 1e-6

    for M, N in test_shapes:
        torch.manual_seed(0)

        x = torch.randn(M, N, dtype=dtype, device="cuda")
        residual = torch.randn(M, N, dtype=dtype, device="cuda")
        weight = torch.randn(N, dtype=dtype, device="cuda")

        # Benchmark separate operations
        t_separate = benchmark(reference_fused_add_rms_norm, x, residual, weight)

        # Benchmark fused kernel
        t_fused = benchmark(fused_add_rms_norm, x, residual, weight)

        speedup = t_separate / t_fused if t_fused > 0 else float("inf")
        shape_str = f"{M} x {N}"
        print(f"{shape_str:<18} {t_separate:<16.4f} {t_fused:<14.4f} {speedup:<.2f}x")

    print("\nNote: Fused kernel eliminates intermediate HBM read/write")
    print("      Performance gains larger on bandwidth-constrained scenarios")


def main():
    print("=" * 70)
    print("Fused Residual Addition + RMSNorm for Ascend cuda")
    print("=" * 70)

    # Verify correctness for float32
    verify_correctness(dtype=torch.float32)

    # Benchmark performance
    benchmark_performance(dtype=torch.float32)


if __name__ == "__main__":
    main()

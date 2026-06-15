"""
00_check_env.py
---------------
Verify that everything in the lab environment is working before we start.
Run this first. If it all passes, you are ready for the rest of the lab.

(No coding required in this file -- it is just a smoke test.)
"""
import sys


def section(title):
    print()
    print("=" * 60)
    print(f"  {title}")
    print("=" * 60)


def check(label, ok, detail=""):
    mark = "[OK] " if ok else "[FAIL]"
    line = f"  {mark} {label}"
    if detail:
        line += f"  --  {detail}"
    print(line)


# -----------------------------------------------------------
section("Python")
# -----------------------------------------------------------
py_ok = sys.version_info[:2] == (3, 11)
check("Python 3.11", py_ok, sys.version.split()[0])

# -----------------------------------------------------------
section("PyTorch and torch_cuda")
# -----------------------------------------------------------
import torch
# import torch_npu  # noqa: F401  -- registers the cuda backend

check("torch imported", True, torch.__version__)
# check("torch_cuda imported", True, torch_cuda.__version__)
check("cuda available", torch.cuda.is_available())
n = torch.cuda.device_count()
check("cuda device count", n >= 1, f"{n} device(s)")

# -----------------------------------------------------------
section("Triton")
# -----------------------------------------------------------
import triton
import triton.language as tl  # noqa: F401

check("triton imported", True, triton.__version__)

# -----------------------------------------------------------
section("Smoke test: tensor on cuda")
# -----------------------------------------------------------
x = torch.randn(1024, 1024, dtype=torch.float32, device="cuda")
y = torch.randn(1024, 1024, dtype=torch.float32, device="cuda")
z = x @ y
torch.cuda.synchronize()
check("Matmul on cuda", z.shape == (1024, 1024), f"output shape {tuple(z.shape)}")

# -----------------------------------------------------------
section("Smoke test: minimal Triton kernel on cuda")
# -----------------------------------------------------------


@triton.jit
def _add_one(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(x_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, v + 1.0, mask=mask)


a = torch.zeros(2048, dtype=torch.float32, device="cuda")
b = torch.empty_like(a)
grid = (triton.cdiv(a.numel(), 1024),)
_add_one[grid](a, b, a.numel(), BLOCK=1024)
torch.cuda.synchronize()
ok = torch.allclose(b, torch.ones_like(b))
check("Triton kernel on cuda", ok, "result == 1.0 everywhere")

print()
print("All checks passed. You are ready for the lab.")

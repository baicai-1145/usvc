"""Fused SwiGLU (gpu-v4 R15): y = a * silu(b) where a,b are the two halves of one
contiguous [.., 2*d] tensor.

Eager chain = split (view, free) -> F.silu(b) [read d + write d] -> a*out [read 2d + write d]
= 5 d-sized DRAM passes. Fused = read 2d from ONE buffer (adjacent halves -> good locality)
+ write d = 3 passes => ~40% traffic cut on the SwiGLU elementwise share.

Backward recomputes silu from the saved gate (no extra activation buffer):
  d_a    = dy * silu(b)
  d_b    = dy * a * silu'(b) = dy*a*s*(1 + b*(1-s)) with s = sigmoid(b)
Writes into one 2*d output buffer (same layout as the input) so the caller stays layout-compatible.

Numerics: sigmoid/silu in fp32 inside the kernel, same single-rounding structure as torch's
silu; matches eager within bf16 1-ulp (verified).
"""
from __future__ import annotations

import torch

from ._compat import _HAS_TRITON

if _HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _swiglu_fwd(x_ptr, y_ptr, n, D: tl.constexpr, BLOCK: tl.constexpr):
        """x [..., 2D] contiguous: a = x[..., :D], b = x[..., D:]. y [..., D]."""
        pid = tl.program_id(0)
        i = pid * BLOCK + tl.arange(0, BLOCK)
        m = i < n
        # element i belongs to row (i // D), lane (i % D)
        row = i // D
        lane = i % D
        a = tl.load(x_ptr + row * 2 * D + lane, mask=m, other=0.0).to(tl.float32)
        b = tl.load(x_ptr + row * 2 * D + D + lane, mask=m, other=0.0).to(tl.float32)
        y = a * (b * tl.sigmoid(b))
        tl.store(y_ptr + i, y.to(y_ptr.dtype.element_ty), mask=m)

    @triton.jit
    def _swiglu_bwd(dy_ptr, x_ptr, dx_ptr, n, D: tl.constexpr, BLOCK: tl.constexpr):
        """dx has the SAME [..., 2D] layout as x: d_a into [..., :D], d_b into [..., D:]."""
        pid = tl.program_id(0)
        i = pid * BLOCK + tl.arange(0, BLOCK)
        m = i < n
        row = i // D
        lane = i % D
        a = tl.load(x_ptr + row * 2 * D + lane, mask=m, other=0.0).to(tl.float32)
        b = tl.load(x_ptr + row * 2 * D + D + lane, mask=m, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + i, mask=m, other=0.0).to(tl.float32)
        s = tl.sigmoid(b)
        silu_b = b * s
        dx_a = dy * silu_b
        dx_b = dy * a * (s * (1.0 + b * (1.0 - s)))
        tl.store(dx_ptr + row * 2 * D + lane, dx_a.to(dx_ptr.dtype.element_ty), mask=m)
        tl.store(dx_ptr + row * 2 * D + D + lane, dx_b.to(dx_ptr.dtype.element_ty), mask=m)


class _SwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        D = x.shape[-1] // 2
        x = x.contiguous()
        y = torch.empty(*x.shape[:-1], D, device=x.device, dtype=x.dtype)
        n = y.numel()
        BLOCK = 1024
        _swiglu_fwd[(triton.cdiv(n, BLOCK),)](x, y, n, D=D, BLOCK=BLOCK, num_warps=4)
        ctx.save_for_backward(x)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, = ctx.saved_tensors
        D = x.shape[-1] // 2
        dx = torch.empty_like(x)
        n = dy.numel()
        BLOCK = 1024
        _swiglu_bwd[(triton.cdiv(n, BLOCK),)](dy.contiguous(), x, dx, n, D=D, BLOCK=BLOCK, num_warps=4)
        return dx


def swiglu(x, last_dim=-1):
    """y = x[..., :d] * silu(x[..., d:]) with the two halves ADJACENT on the last dim.
    Falls back to the eager split when triton is unavailable / not CUDA / last_dim != -1."""
    if not (_HAS_TRITON and x.is_cuda and last_dim == -1 and x.shape[-1] % 2 == 0):
        a, b = torch.split(x, x.shape[-1] // 2, dim=-1)
        return a * torch.nn.functional.silu(b)
    return _SwiGLU.apply(x)

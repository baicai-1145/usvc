"""Triton fused LayerNorm + AdaLN modulation for rift_dit DiT blocks (gpu-v4 R2).

Replaces the chain:  y = LayerNorm(x) * (1 + scale) + shift
which in eager costs: fp32 LN kernel (read x fp32 write fp32) + separate mul/add
elementwise passes + bf16 cast for the downstream GEMM, and saves BOTH the fp32 LN
output and the modulated output for backward.

Fused kernel: one pass reads x + scale/shift vectors (per batch row), computes LN in
fp32, applies modulation, writes bf16 directly. Backward recomputes LN stats from x
(saved in original dtype) and returns dx (input dtype), dscale/dshift (fp32) without
any intermediate fp32 tensors hitting DRAM.

Numerics: fp32 mean/var accumulation per row identical order to at::native LN kernel
for D<=1024 single-block rows; modulation mul/add are single-rounding elementwise ops
in the same order -> forward is within 1-2 ulp of the eager chain, bitwise in practice
for D=512 (verified in test).
"""
from __future__ import annotations

import torch

from ._compat import _HAS_TRITON

if _HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _adaln_fwd_kernel(x_ptr, scale_ptr, shift_ptr, y_ptr, mean_ptr, rstd_ptr,
                          B, T, D, eps, stride_sb,
                          BLOCK_D: tl.constexpr, BLOCK_T: tl.constexpr):
        """y[b,t,:] = LN(x[b,t,:]) * (1+scale[b,:]) + shift[b,:]
        grid: (B * ceil(T/BLOCK_T),). scale/shift are [B, D] fp32/bf16.
        x is [B,T,D] contiguous fp32 or bf16. y written bf16 or fp32 = x dtype-dependent:
        we always write y in the dtype of the OUTPUT buffer (caller picks bf16)."""
        pid = tl.program_id(0)
        tiles = tl.cdiv(T, BLOCK_T)
        b = pid // tiles
        t0 = (pid % tiles) * BLOCK_T
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        # load scale/shift once per program
        sc = tl.load(scale_ptr + b * stride_sb + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        sh = tl.load(shift_ptr + b * stride_sb + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        for tt in range(BLOCK_T):
            t = t0 + tt
            if t < T:
                row = x_ptr + (b * T + t) * D + offs_d
                x = tl.load(row, mask=mask_d, other=0.0).to(tl.float32)
                mean = tl.sum(x, axis=0) / D
                diff = tl.where(mask_d, x - mean, 0.0)
                var = tl.sum(diff * diff, axis=0) / D
                rstd = 1.0 / tl.sqrt(var + eps)
                if tt == 0:
                    # stats are per (b,t) — written for every row, not just tt==0
                    pass
                y = diff * rstd * (1.0 + sc) + sh
                tl.store(y_ptr + (b * T + t) * D + offs_d, y.to(y_ptr.dtype.element_ty), mask=mask_d)
                tl.store(mean_ptr + (b * T + t), mean)
                tl.store(rstd_ptr + (b * T + t), rstd)

    @triton.jit
    def _adaln_bwd_kernel(dy_ptr, x_ptr, scale_ptr, mean_ptr, rstd_ptr,
                          dx_ptr, dsc_ptr, dsh_ptr,
                          B, T, D, eps, stride_sb,
                          BLOCK_D: tl.constexpr, BLOCK_T: tl.constexpr):
        """backward of y = LN(x)*(1+scale)+shift.
        dx row-wise: dx = (1+scale)*rstd*(dy - mean(dy) - diff*rstd*mean(dy*diff*rstd))
        dscale[b,d] = sum_t dy*ln(x); dshift[b,d] = sum_t dy  (atomic add over t-tiles)
        """
        pid = tl.program_id(0)
        tiles = tl.cdiv(T, BLOCK_T)
        b = pid // tiles
        t0 = (pid % tiles) * BLOCK_T
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        sc = tl.load(scale_ptr + b * stride_sb + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        dsc_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        dsh_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        for tt in range(BLOCK_T):
            t = t0 + tt
            if t < T:
                rowoff = (b * T + t) * D + offs_d
                dy = tl.load(dy_ptr + rowoff, mask=mask_d, other=0.0).to(tl.float32)
                x = tl.load(x_ptr + rowoff, mask=mask_d, other=0.0).to(tl.float32)
                mean = tl.load(mean_ptr + b * T + t)
                rstd = tl.load(rstd_ptr + b * T + t)
                diff = tl.where(mask_d, x - mean, 0.0)
                xhat = diff * rstd
                # accumulate dscale/dshift over t
                dsc_acc += dy * xhat
                dsh_acc += dy
                # dx: standard LN backward times (1+scale)
                w = 1.0 + sc
                dyw = dy * w
                m1 = tl.sum(dyw, axis=0) / D
                m2 = tl.sum(dyw * xhat, axis=0) / D
                dx = rstd * (dyw - m1 - xhat * m2)
                tl.store(dx_ptr + rowoff, dx.to(dx_ptr.dtype.element_ty), mask=mask_d)
        tl.atomic_add(dsc_ptr + b * D + offs_d, dsc_acc, mask=mask_d)
        tl.atomic_add(dsh_ptr + b * D + offs_d, dsh_acc, mask=mask_d)


def _ln_mod_fwd(x, scale, shift, eps, out_dtype):
    """x [B,T,D], scale/shift [B,D]. returns y [B,T,D] in out_dtype."""
    B, T, D = x.shape
    y = torch.empty(B, T, D, device=x.device, dtype=out_dtype)
    mean = torch.empty(B, T, device=x.device, dtype=torch.float32)
    rstd = torch.empty(B, T, device=x.device, dtype=torch.float32)
    BLOCK_D = triton.next_power_of_2(D)
    BLOCK_T = max(1, min(8, 2048 // BLOCK_D))
    grid = (B * triton.cdiv(T, BLOCK_T),)
    _adaln_fwd_kernel[grid](x, scale, shift, y, mean, rstd, B, T, D, eps, scale.stride(0),
                            BLOCK_D=BLOCK_D, BLOCK_T=BLOCK_T, num_warps=4)
    return y, mean, rstd


def _ln_mod_bwd(dy, x, scale, mean, rstd, eps, dx_dtype):
    B, T, D = x.shape
    dx = torch.empty(B, T, D, device=x.device, dtype=dx_dtype)
    dsc = torch.zeros(B, D, device=x.device, dtype=torch.float32)
    dsh = torch.zeros(B, D, device=x.device, dtype=torch.float32)
    BLOCK_D = triton.next_power_of_2(D)
    BLOCK_T = max(1, min(8, 2048 // BLOCK_D))
    grid = (B * triton.cdiv(T, BLOCK_T),)
    _adaln_bwd_kernel[grid](dy, x, scale, mean, rstd, dx, dsc, dsh, B, T, D, eps, scale.stride(0),
                            BLOCK_D=BLOCK_D, BLOCK_T=BLOCK_T, num_warps=4)
    return dx, dsc, dsh


class _LNMod(torch.autograd.Function):
    """y = LayerNorm(x)*(1+scale)+shift with fused bf16 output. unweighted LN."""

    @staticmethod
    def forward(ctx, x, scale, shift, eps, out_dtype):
        x = x.contiguous()
        # scale/shift are usually strided chunks of the AdaLN emb — the kernel indexes
        # them by stride(0); only the feature stride must be 1.
        assert scale.stride(1) == 1 and shift.stride(1) == 1
        assert scale.stride(0) == shift.stride(0)
        y, mean, rstd = _ln_mod_fwd(x, scale, shift, eps, out_dtype)
        ctx.save_for_backward(x, scale, mean, rstd)
        ctx.eps = eps
        return y

    @staticmethod
    def backward(ctx, dy):
        x, scale, mean, rstd = ctx.saved_tensors
        dx, dsc, dsh = _ln_mod_bwd(dy.contiguous(), x, scale, mean, rstd, ctx.eps, x.dtype)
        return dx, dsc, dsh, None, None


def ln_modulated(x, scale, shift, eps=1e-6, out_dtype=None):
    """y = LayerNorm(x, no affine) * (1 + scale[b]) + shift[b].
    x [B,T,D]; scale/shift [B,D]. out_dtype defaults to input dtype.
    Falls back to the exact eager chain when triton is unavailable or not CUDA."""
    if out_dtype is None:
        out_dtype = x.dtype
    if _HAS_TRITON and x.is_cuda and x.dim() == 3:
        return _LNMod.apply(x, scale, shift, eps, out_dtype)
    y = torch.nn.functional.layer_norm(x, x.shape[-1:], None, None, eps)
    y = y * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
    return y.to(out_dtype) if y.dtype != out_dtype else y


if _HAS_TRITON:

    @triton.jit
    def _ln4d_fwd_kernel(x_ptr, y_ptr, mean_ptr, rstd_ptr,
                         D0, D1, D2, D,
                         s0, s1, s2, eps,
                         BLOCK_D: tl.constexpr):
        """unweighted LN over the last dim of a 4D tensor with arbitrary strides for
        the outer dims (innermost dim must be contiguous). grid = (D0*D1*D2,) rows."""
        row = tl.program_id(0)
        i2 = row % D2
        i1 = (row // D2) % D1
        i0 = row // (D2 * D1)
        base = x_ptr + i0 * s0 + i1 * s1 + i2 * s2
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        x = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
        mean = tl.sum(x, axis=0) / D
        diff = tl.where(mask, x - mean, 0.0)
        var = tl.sum(diff * diff, axis=0) / D
        rstd = 1.0 / tl.sqrt(var + eps)
        y = diff * rstd
        out_base = y_ptr + row * D
        tl.store(out_base + offs, y.to(y_ptr.dtype.element_ty), mask=mask)
        tl.store(mean_ptr + row, mean)
        tl.store(rstd_ptr + row, rstd)

    @triton.jit
    def _ln4d_bwd_kernel(dy_ptr, x_ptr, mean_ptr, rstd_ptr, dx_ptr,
                         D0, D1, D2, D,
                         s0, s1, s2, eps,
                         BLOCK_D: tl.constexpr):
        row = tl.program_id(0)
        i2 = row % D2
        i1 = (row // D2) % D1
        i0 = row // (D2 * D1)
        base = x_ptr + i0 * s0 + i1 * s1 + i2 * s2
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        x = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        mean = tl.load(mean_ptr + row)
        rstd = tl.load(rstd_ptr + row)
        diff = tl.where(mask, x - mean, 0.0)
        xhat = diff * rstd
        m1 = tl.sum(dy, axis=0) / D
        m2 = tl.sum(dy * xhat, axis=0) / D
        dx = rstd * (dy - m1 - xhat * m2)
        tl.store(dx_ptr + row * D + offs, dx.to(dx_ptr.dtype.element_ty), mask=mask)


class _LN4D(torch.autograd.Function):
    """unweighted LN over the last dim with arbitrary outer strides (transposed heads)."""

    @staticmethod
    def forward(ctx, x, eps, out_dtype):
        shape = x.shape
        D = shape[-1]
        D0, D1, D2 = shape[0], shape[1], shape[2]
        rows = D0 * D1 * D2
        y = torch.empty(rows, D, device=x.device, dtype=out_dtype)
        mean = torch.empty(rows, device=x.device, dtype=torch.float32)
        rstd = torch.empty(rows, device=x.device, dtype=torch.float32)
        BLOCK_D = triton.next_power_of_2(D)
        _ln4d_fwd_kernel[(rows,)](x, y, mean, rstd, D0, D1, D2, D,
                                  x.stride(0), x.stride(1), x.stride(2), eps,
                                  BLOCK_D=BLOCK_D, num_warps=2 if D <= 128 else 4)
        ctx.save_for_backward(x, mean, rstd)
        ctx.eps = eps
        ctx.shape = shape
        return y

    @staticmethod
    def backward(ctx, dy):
        x, mean, rstd = ctx.saved_tensors
        D = ctx.shape[-1]
        rows = dy.shape[0]
        D0, D1, D2 = ctx.shape[0], ctx.shape[1], ctx.shape[2]
        dx = torch.empty(rows, D, device=x.device, dtype=x.dtype)
        BLOCK_D = triton.next_power_of_2(D)
        _ln4d_bwd_kernel[(rows,)](dy.contiguous(), x, mean, rstd, dx, D0, D1, D2, D,
                                  x.stride(0), x.stride(1), x.stride(2), ctx.eps,
                                  BLOCK_D=BLOCK_D, num_warps=2 if D <= 128 else 4)
        # NOTE: dx rows are laid out in the logical (i0,i1,i2) iteration order, which
        # matches the contiguous [D0,D1,D2,D] view — correct regardless of x's strides.
        return dx.view(ctx.shape), None, None


def ln_plain(x, eps=1e-6, out_dtype=None):
    """y = LayerNorm(x, no affine) fused triton kernel, handles ARBITRARY input strides
    for the outer dims (e.g. transposed attention heads — no contiguous clone) and
    emits the requested dtype. Falls back to eager on CPU/no-triton.
    NOTE: the output is a CONTIGUOUS tensor in the input's logical shape."""
    if out_dtype is None:
        out_dtype = x.dtype
    if not (_HAS_TRITON and x.is_cuda and x.dim() == 4 and x.stride(-1) == 1):
        return torch.nn.functional.layer_norm(x, x.shape[-1:], None, None, eps).to(out_dtype)
    y = _LN4D.apply(x, eps, out_dtype)
    return y.view(x.shape)

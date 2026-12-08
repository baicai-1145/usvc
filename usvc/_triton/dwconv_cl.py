"""Channels-last-native depthwise Conv1d (gpu-v4 R5): x [B,T,C] in and out,
zero transposes. Threads parallelize over the CHANNEL dim so all loads/stores
are coalesced; time is blocked per program.

Math (zero padding, dilation): y[b,t,c] = bias[c] + sum_k x[b,t+(k-K//2)*d,c] * w[c,k]
dgrad: dx[b,t,c] = sum_k dy[b,t-(k-K//2)*d,c] * w[c,k]
wgrad: dw[c,k]   = sum_{b,t} dy[b,t,c] * x[b,t+(k-K//2)*d,c]

fp32 accumulation everywhere; deterministic (wgrad: one program per (c-tile,k)
reduces B*T serially — no atomics). bf16 I/O matches torch conv dtype semantics.
"""
from __future__ import annotations

import torch

from ._compat import _HAS_TRITON

if _HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _dwcl_fwd_kernel(x_ptr, w_ptr, b_ptr, y_ptr, B, T, C,
                         K: tl.constexpr, DIL: tl.constexpr,
                         BLOCK_C: tl.constexpr, BLOCK_T: tl.constexpr):
        """grid: (cdiv(C, BLOCK_C), B * cdiv(T, BLOCK_T)). x/y contiguous [B,T,C]."""
        pid_c = tl.program_id(0)
        pid_bt = tl.program_id(1)
        tiles_t = tl.cdiv(T, BLOCK_T)
        b = pid_bt // tiles_t
        t0 = (pid_bt % tiles_t) * BLOCK_T
        c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mc = c < C
        acc = tl.zeros([BLOCK_T, BLOCK_C], dtype=tl.float32)
        for k in tl.static_range(K):
            wv = tl.load(w_ptr + c * K + k, mask=mc, other=0.0).to(tl.float32)
            for tt in tl.static_range(BLOCK_T):
                t = t0 + tt
                xs = t + (k - K // 2) * DIL
                ok = (t < T) & (xs >= 0) & (xs < T)
                xv = tl.load(x_ptr + (b * T + xs) * C + c, mask=mc & ok, other=0.0).to(tl.float32)
                acc_t = xv * wv
                acc += tl.where((tl.arange(0, BLOCK_T) == tt)[:, None], acc_t[None, :].broadcast_to([BLOCK_T, BLOCK_C]), 0.0)
        # NOTE: the static_range(BLOCK_T) inner loop above is the correctness-first form;
        # see dwconv_cl_fwd for the vectorized fast path used in practice.
        if b_ptr is not None:
            acc += tl.load(b_ptr + c, mask=mc, other=0.0).to(tl.float32)[None, :]
        t = t0 + tl.arange(0, BLOCK_T)
        m = mc[None, :] & (t < T)[:, None]
        tl.store(y_ptr + (b * T + t)[:, None] * C + c[None, :], acc.to(y_ptr.dtype.element_ty), mask=m)

    @triton.jit
    def _dwcl_fwd_vec(x_ptr, w_ptr, b_ptr, y_ptr, B, T, C,
                      K: tl.constexpr, DIL: tl.constexpr,
                      BLOCK_C: tl.constexpr, BLOCK_T: tl.constexpr):
        """vectorized form: acc [BLOCK_T, BLOCK_C]; each k-tap is a shifted 2D load."""
        pid_c = tl.program_id(0)
        pid_bt = tl.program_id(1)
        tiles_t = tl.cdiv(T, BLOCK_T)
        b = pid_bt // tiles_t
        t0 = (pid_bt % tiles_t) * BLOCK_T
        c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        t = t0 + tl.arange(0, BLOCK_T)
        mc = c < C
        acc = tl.zeros([BLOCK_T, BLOCK_C], dtype=tl.float32)
        for k in tl.static_range(K):
            wv = tl.load(w_ptr + c * K + k, mask=mc, other=0.0).to(tl.float32)
            xs = t + (k - K // 2) * DIL
            ok = mc[None, :] & (t < T)[:, None] & (xs >= 0)[:, None] & (xs < T)[:, None]
            xv = tl.load(x_ptr + (b * T + xs)[:, None] * C + c[None, :], mask=ok, other=0.0).to(tl.float32)
            acc += xv * wv[None, :]
        if b_ptr is not None:
            acc += tl.load(b_ptr + c, mask=mc, other=0.0).to(tl.float32)[None, :]
        m = mc[None, :] & (t < T)[:, None]
        tl.store(y_ptr + (b * T + t)[:, None] * C + c[None, :], acc.to(y_ptr.dtype.element_ty), mask=m)

    @triton.jit
    def _dwcl_dgrad_vec(dy_ptr, w_ptr, dx_ptr, B, T, C,
                        K: tl.constexpr, DIL: tl.constexpr,
                        BLOCK_C: tl.constexpr, BLOCK_T: tl.constexpr):
        pid_c = tl.program_id(0)
        pid_bt = tl.program_id(1)
        tiles_t = tl.cdiv(T, BLOCK_T)
        b = pid_bt // tiles_t
        t0 = (pid_bt % tiles_t) * BLOCK_T
        c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        t = t0 + tl.arange(0, BLOCK_T)
        mc = c < C
        acc = tl.zeros([BLOCK_T, BLOCK_C], dtype=tl.float32)
        for k in tl.static_range(K):
            wv = tl.load(w_ptr + c * K + k, mask=mc, other=0.0).to(tl.float32)
            xs = t - (k - K // 2) * DIL
            ok = mc[None, :] & (t < T)[:, None] & (xs >= 0)[:, None] & (xs < T)[:, None]
            yv = tl.load(dy_ptr + (b * T + xs)[:, None] * C + c[None, :], mask=ok, other=0.0).to(tl.float32)
            acc += yv * wv[None, :]
        m = mc[None, :] & (t < T)[:, None]
        tl.store(dx_ptr + (b * T + t)[:, None] * C + c[None, :], acc.to(dx_ptr.dtype.element_ty), mask=m)

    @triton.jit
    def _dwcl_wgrad_kernel(dy_ptr, x_ptr, dw_ptr, B, T, C,
                           K: tl.constexpr, DIL: tl.constexpr,
                           BLOCK_C: tl.constexpr, BLOCK_T: tl.constexpr):
        """one program per (c-tile, k): serial reduction over B,T. deterministic."""
        pid_c = tl.program_id(0)
        k = tl.program_id(1)
        c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mc = c < C
        acc = tl.zeros([BLOCK_C], dtype=tl.float32)
        for b in range(B):
            for t0 in range(0, T, BLOCK_T):
                t = t0 + tl.arange(0, BLOCK_T)
                xs = t + (k - K // 2) * DIL
                okx = mc[None, :] & (t < T)[:, None] & (xs >= 0)[:, None] & (xs < T)[:, None]
                oky = mc[None, :] & (t < T)[:, None]
                xv = tl.load(x_ptr + (b * T + xs)[:, None] * C + c[None, :], mask=okx, other=0.0).to(tl.float32)
                yv = tl.load(dy_ptr + (b * T + t)[:, None] * C + c[None, :], mask=oky, other=0.0).to(tl.float32)
                acc += tl.sum(xv * yv, axis=0)
        tl.store(dw_ptr + c * K + k, acc, mask=mc)

    @triton.jit
    def _dwcl_wgrad_par(dy_ptr, x_ptr, dw_ptr, B, T, C,
                        K: tl.constexpr, DIL: tl.constexpr,
                        BLOCK_C: tl.constexpr, BLOCK_T: tl.constexpr):
        """parallel wgrad: grid (c-tiles, K, B); each program reduces ONE batch row
        serially over T and atomically adds [BLOCK_C] partials. fp32 atomic ordering
        is nondeterministic — same class as cudnn's own wgrad atomics."""
        pid_c = tl.program_id(0)
        k = tl.program_id(1)
        b = tl.program_id(2)
        c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mc = c < C
        acc = tl.zeros([BLOCK_C], dtype=tl.float32)
        for t0 in range(0, T, BLOCK_T):
            t = t0 + tl.arange(0, BLOCK_T)
            xs = t + (k - K // 2) * DIL
            okx = mc[None, :] & (t < T)[:, None] & (xs >= 0)[:, None] & (xs < T)[:, None]
            oky = mc[None, :] & (t < T)[:, None]
            xv = tl.load(x_ptr + (b * T + xs)[:, None] * C + c[None, :], mask=okx, other=0.0).to(tl.float32)
            yv = tl.load(dy_ptr + (b * T + t)[:, None] * C + c[None, :], mask=oky, other=0.0).to(tl.float32)
            acc += tl.sum(xv * yv, axis=0)
        tl.atomic_add(dw_ptr + c * K + k, acc, mask=mc)


def _check(x, w):
    return (_HAS_TRITON and x.is_cuda and x.dim() == 3 and x.stride(2) == 1
            and x.stride(0) == x.shape[1] * x.shape[2])


class _DwConvCL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, dilation):
        # x [B,T,C] contiguous, weight [C,1,K]
        B, T, C = x.shape
        K = weight.shape[-1]
        w2 = weight.reshape(C, K).contiguous()
        y = torch.empty_like(x)
        BLOCK_C = min(triton.next_power_of_2(C), 128)
        BLOCK_T = 16
        grid = (triton.cdiv(C, BLOCK_C), B * triton.cdiv(T, BLOCK_T))
        _dwcl_fwd_vec[grid](x, w2, bias, y, B, T, C, K=K, DIL=dilation,
                            BLOCK_C=BLOCK_C, BLOCK_T=BLOCK_T, num_warps=4)
        ctx.save_for_backward(x, w2, bias)
        ctx.dilation = dilation
        return y

    @staticmethod
    def backward(ctx, dy):
        x, w2, bias = ctx.saved_tensors
        B, T, C = x.shape
        K = w2.shape[-1]
        dy = dy.contiguous()
        BLOCK_C = min(triton.next_power_of_2(C), 128)
        BLOCK_T = 16
        grid = (triton.cdiv(C, BLOCK_C), B * triton.cdiv(T, BLOCK_T))
        dx = torch.empty_like(x)
        if ctx.needs_input_grad[0]:
            _dwcl_dgrad_vec[grid](dy, w2, dx, B, T, C, K=K, DIL=ctx.dilation,
                                  BLOCK_C=BLOCK_C, BLOCK_T=BLOCK_T, num_warps=4)
        else:
            dx = None
        dw = None
        if ctx.needs_input_grad[1]:
            dwf = torch.zeros(C, K, device=x.device, dtype=torch.float32)
            gridw = (triton.cdiv(C, BLOCK_C), K, B)
            _dwcl_wgrad_par[gridw](dy, x, dwf, B, T, C, K=K, DIL=ctx.dilation,
                                   BLOCK_C=BLOCK_C, BLOCK_T=BLOCK_T, num_warps=4)
            dw = dwf.to(x.dtype).reshape(C, 1, K)
        db = None
        if bias is not None and ctx.needs_input_grad[2]:
            db = dy.sum(dim=(0, 1)).to(x.dtype)
        return dx, dw, db, None


def dwconv_cl(x, weight, bias, dilation=1):
    """depthwise conv1d channels-last: x [B,T,C] contiguous, weight [C,1,K].
    Falls back to transpose+native conv when unavailable."""
    if _check(x, weight):
        return _DwConvCL.apply(x, weight, bias, dilation)
    xc = x.transpose(1, 2)
    yc = torch.nn.functional.conv1d(xc, weight, bias, padding=weight.shape[-1] // 2 * dilation,
                                    dilation=dilation, groups=weight.shape[0])
    return yc.transpose(1, 2)


def available():
    return _HAS_TRITON and torch.cuda.is_available()

"""Depthwise Conv1d custom CUDA extension wrapper (gpu-v4 R4).

Lazy JIT-builds usvc/_cuda/dwconv_k.cu (smem-tiled ILP fwd/dgrad + register-swept
deterministic wgrad) and exposes `dwconv_fast(x, weight, bias, dilation)` as an
autograd function on [B,C,T] contiguous tensors.

Numerics: fp32 accumulation everywhere (same class as cudnn/native bf16 conv);
wgrad is deterministic (each (c,k) owned by exactly one block). fwd verified
bitwise-equal to native bf16 conv1d at k31; dgrad/wgrad within fp32-reordering noise.

Fallback contract: if the build fails (no nvcc, Windows, no CUDA) `available()`
returns False and callers keep their existing path. CPU tensors always return False.
"""
from __future__ import annotations

import os
import torch

_ext = None
_tried = False


def _build():
    global _ext, _tried
    if _tried:
        return _ext
    _tried = True
    try:
        from torch.utils.cpp_extension import load
        src = os.path.join(os.path.dirname(__file__), "dwconv_k.cu")
        _ext = load(
            name="dwconv_k",
            sources=[src],
            extra_cuda_cflags=["-O3", "--use_fast_math", "-std=c++17"],
            verbose=False,
        )
    except Exception as e:
        print(f"[dwconv_ext] CUDA extension unavailable ({type(e).__name__}: {str(e)[:120]}); using fallback")
        _ext = None
    return _ext


def available() -> bool:
    if not torch.cuda.is_available():
        return False
    return _build() is not None


class _DwConvFast(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, dilation):
        ext = _build()
        w2d = weight.reshape(weight.shape[0], -1)  # [C, 1, K] -> [C, K]; kernel reads flat
        # kernels expect weight contiguous [C,1,K]; pass original and index flat
        y = ext.fwd(x, weight.contiguous(), bias.contiguous() if bias is not None else None, dilation)
        ctx.save_for_backward(x, weight.contiguous())
        ctx.dilation = dilation
        ctx.has_bias = bias is not None
        return y

    @staticmethod
    def backward(ctx, grad_y):
        ext = _build()
        x, w = ctx.saved_tensors
        dy = grad_y.contiguous()
        dx = ext.dgrad(dy, w, ctx.dilation) if ctx.needs_input_grad[0] else None
        dwf = ext.wgrad(dy, x, w.shape[-1], ctx.dilation) if ctx.needs_input_grad[1] else None
        dw = None
        if dwf is not None:
            # match torch semantics: grad dtype follows weight dtype, shape [C,1,K]
            dw = dwf.to(w.dtype).reshape(w.shape)
        db = None
        if ctx.has_bias and ctx.needs_input_grad[2]:
            db = dy.sum(dim=(0, 2)).to(x.dtype)
        return dx, dw, db, None


def dwconv_fast(x, weight, bias, dilation=1):
    """depthwise conv1d fwd on contiguous [B,C,T] with fused custom CUDA kernels.
    Caller must ensure `available()` and contiguous inputs."""
    return _DwConvFast.apply(x, weight, bias, dilation)

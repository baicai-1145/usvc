"""Triton fused elementwise epilogues for the NSF-HiFiGAN inference chain (task-4)。

融合 leaky_relu+residual_add: 原 ResBlock 尾部 `conv2(leaky(x2)) + x` 在 eager 是
conv -> leaky(elementwise) -> add(elementwise) 三次全量内存往返; 融合后 conv 输出
直接进 fused kernel 一次读写。数学与 torch 逐位一致 (fp16/fp32 下 leaky_relu 与
add 均为单舍入逐元素 op, 串联顺序不变即逐位等价)。

输入张量均视为 contiguous fp16/fp32 (channels_last conv 输出物理连续)。
"""
import torch

from ._compat import _HAS_TRITON

if _HAS_TRITON:
    import triton
    import triton.language as tl
else:
    class _TritonStub:
        @staticmethod
        def jit(fn=None, **kw):
            return fn if fn is not None else (lambda f: f)
    triton = _TritonStub()

    class _TlStub:
        # constexpr 占位：注解在 def 时求值（即使 jit 是 no-op），缺失会让整个模块
        # import 失败，从而连 torch fallback 都用不了（Windows 回归，task-17 修复）。
        constexpr = object()

    tl = _TlStub()


@triton.jit
def _leaky_add_kernel(x_ptr, r_ptr, out_ptr, n, slope, BLOCK: tl.constexpr):
    """out = leaky_relu(x, slope) + residual, elementwise bitwise-exact vs torch:
    leaky_relu: x>0 ? x : x*slope (torch uses where, single rounding per element);
    add: single rounding fp add. 顺序融合不改任何一次舍入。"""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    r = tl.load(r_ptr + offs, mask=mask, other=0.0)
    y = tl.where(x > 0.0, x, x * slope)
    tl.store(out_ptr + offs, y + r, mask=mask)


def leaky_add(x, residual, slope=0.1, out=None):
    """fused leaky_relu(x, slope) + residual. x/residual 同形状 contiguous。"""
    if not x.is_contiguous():
        x = x.contiguous()
    if not residual.is_contiguous():
        residual = residual.contiguous()
    if out is None:
        out = torch.empty_like(x)
    if _HAS_TRITON and x.is_cuda:
        n = x.numel()
        BLOCK = 1024
        _leaky_add_kernel[(triton.cdiv(n, BLOCK),)](x, residual, out, n, float(slope),
                                                    BLOCK=BLOCK, num_warps=4)
        return out
    return torch.nn.functional.leaky_relu(x, slope) + residual


@triton.jit
def _add_mul_kernel(a_ptr, b_ptr, out_ptr, n, scale, BLOCK: tl.constexpr):
    """out = (a + b) * scale — used for the resblock 3-way mean when nk==3:
    ((r1+r2)+r3)/3 == ((r1+r2)+r3)*(1/3)? NOT bitwise (div vs mul differ)!
    This kernel implements fused (a+b)/scale with true division to stay bitwise."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    a = tl.load(a_ptr + offs, mask=mask, other=0.0)
    b = tl.load(b_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, (a + b) / scale, mask=mask)


def add_div(a, b, divisor, out=None):
    """fused (a + b) / divisor, bitwise vs torch two-op sequence."""
    if not a.is_contiguous():
        a = a.contiguous()
    if not b.is_contiguous():
        b = b.contiguous()
    if out is None:
        out = torch.empty_like(a)
    if _HAS_TRITON and a.is_cuda:
        n = a.numel()
        BLOCK = 1024
        _add_mul_kernel[(triton.cdiv(n, BLOCK),)](a, b, out, n, float(divisor),
                                                  BLOCK=BLOCK, num_warps=4)
        return out
    return (a + b) / divisor


@triton.jit
def _add3_div_kernel(a_ptr, b_ptr, c_ptr, out_ptr, n, divisor, BLOCK: tl.constexpr):
    """out = ((a+b)+c)/divisor — bitwise vs the torch op sequence (single rounding each,
    same association order as sum()/nk)."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    a = tl.load(a_ptr + offs, mask=mask, other=0.0)
    b = tl.load(b_ptr + offs, mask=mask, other=0.0)
    c = tl.load(c_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, ((a + b) + c) / divisor, mask=mask)


def add3_div(a, b, c, divisor, out=None):
    """fused ((a+b)+c)/divisor, bitwise vs torch three-op sequence."""
    for t in (a, b, c):
        if not t.is_contiguous():
            t = t.contiguous()
    if a is not None and not a.is_contiguous():
        a = a.contiguous()
    if not b.is_contiguous():
        b = b.contiguous()
    if not c.is_contiguous():
        c = c.contiguous()
    if out is None:
        out = torch.empty_like(a)
    if _HAS_TRITON and a.is_cuda:
        n = a.numel()
        BLOCK = 1024
        _add3_div_kernel[(triton.cdiv(n, BLOCK),)](a, b, c, out, n, float(divisor),
                                                   BLOCK=BLOCK, num_warps=4)
        return out
    return ((a + b) + c) / divisor

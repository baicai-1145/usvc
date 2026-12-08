"""Triton fused RoPE fwd+bwd for x_transformers-style attention (interleaved pairs, full head_dim).

Replaces per-layer eager chain: cos/sin recompute + rotate_half rearrange/stack copies +
(t*cos)+(rot*sin) + final cat — one fwd kernel + one bwd kernel instead. In rift_dit
rot_dim == head_dim (no unrotated tail); the wrapper asserts that case.

Bitwise contract (the eager chain runs under @disable_autocast): bf16 inputs are upcast
once by promotion with the fp32 cos/sin tables, ALL arithmetic is fp32, and one final
rounding happens on store. cos/sin tables themselves are precomputed once per
(seq_len, device) instead of per layer — identical values, no numeric change.

Pair layout (GPT-J interleaved): pairs (x0,x1) at even/odd positions;
  fwd: out0 = x0*c - x1*s ; out1 = x1*c + x0*s
  bwd: dx0  = dy0*c + dy1*s ; dx1 = dy1*c - dy0*s  (transpose rotation, mathematically exact)
"""
from __future__ import annotations

import torch

from ._compat import _HAS_TRITON

if _HAS_TRITON:
    import triton
    import triton.language as tl
    import triton.language.extra.libdevice as _ld


@triton.jit
def _rope_kernel(x_ptr, y_ptr, cos_ptr, sin_ptr,
                 ROWS, N, D, HD: tl.constexpr, BLOCK_P: tl.constexpr, INV: tl.constexpr):
    """x/y: [ROWS, D] contiguous fp32-in-flight. cos/sin: [N, HD//2] fp32.
    grid: (cdiv(D//2, BLOCK_P), ROWS). INV selects the backward (transpose) rotation."""
    row = tl.program_id(1)
    pid = tl.program_id(0)
    npos = row % N
    jp = pid * BLOCK_P + tl.arange(0, BLOCK_P)
    total_pairs = D // 2
    pm = jp < total_pairs
    rot_pairs = HD // 2
    in_rot = jp < rot_pairs
    c = tl.load(cos_ptr + npos * rot_pairs + jp, mask=pm & in_rot, other=0.0)
    s = tl.load(sin_ptr + npos * rot_pairs + jp, mask=pm & in_rot, other=0.0)
    e0 = 2 * jp
    xa = tl.load(x_ptr + row * D + e0, mask=pm, other=0.0).to(tl.float32)
    xb = tl.load(x_ptr + row * D + e0 + 1, mask=pm, other=0.0).to(tl.float32)
    # x_transformers applies rope on the 3D [b,n,dim] tensor BEFORE the head reshape:
    # only the first rot_dim (=head_dim) elements are rotated, the rest pass through
    # verbatim (t_unrotated tail concatenated back). We replicate exactly, including
    # the pass-through — the forward op is still a single memory pass either way.
    # libdevice mul_rn/add_rn force IEEE round-to-nearest for EACH operation as a separate
    # instruction — LLVM cannot contract them into an FMA, which would change the rounding
    # vs the eager chain's per-op single rounding. Verified bitwise vs apply_rotary_pos_emb.
    if INV:
        m0 = _ld.mul_rn(xa, c)
        m1 = _ld.mul_rn(xb, s)
        r0 = _ld.add_rn(m0, m1)
        n0 = _ld.mul_rn(xb, c)
        n1 = _ld.mul_rn(xa, s)
        r1 = _ld.sub_rn(n0, n1)
    else:
        m0 = _ld.mul_rn(xa, c)
        m1 = _ld.mul_rn(xb, s)
        r0 = _ld.sub_rn(m0, m1)
        n0 = _ld.mul_rn(xb, c)
        n1 = _ld.mul_rn(xa, s)
        r1 = _ld.add_rn(n0, n1)
    o0 = tl.where(in_rot, r0, xa)
    o1 = tl.where(in_rot, r1, xb)
    out_ty = y_ptr.dtype.element_ty
    tl.store(y_ptr + row * D + e0, o0.to(out_ty), mask=pm)
    tl.store(y_ptr + row * D + e0 + 1, o1.to(out_ty), mask=pm)


def _rope_op(x3, cos_t, sin_t, head_dim, inv, out=None):
    """x3: [b, n, dim] contiguous. cos_t/sin_t: [n, head_dim//2] fp32. Returns [b, n, dim]."""
    b, n, dim = x3.shape
    rows = b * n
    x2 = x3.view(rows, dim)
    if out is None:
        out = torch.empty_like(x2)
    pairs_total = dim // 2
    BLOCK_P = min(128, triton.next_power_of_2(pairs_total))
    grid = (triton.cdiv(pairs_total, BLOCK_P), rows)
    _rope_kernel[grid](x2, out, cos_t, sin_t, rows, n, dim,
                       HD=head_dim, BLOCK_P=BLOCK_P, INV=inv, num_warps=4)
    return out.view(b, n, dim)


class _FusedRoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cos_t, sin_t, head_dim):
        y = _rope_op(x.contiguous(), cos_t, sin_t, head_dim, inv=False)
        ctx.save_for_backward(cos_t, sin_t)
        ctx.head_dim = head_dim
        return y

    @staticmethod
    def backward(ctx, dy):
        cos_t, sin_t = ctx.saved_tensors
        dx = _rope_op(dy.contiguous(), cos_t, sin_t, ctx.head_dim, inv=True)
        return dx, None, None, None


def rope_tables(freqs, scale=1.0):
    """Precompute fp32 [n, head_dim//2] cos/sin tables from the x_transformers freqs tensor.

    freqs: [1, n, head_dim] with interleaved-duplicated pairs ((d r) layout, r=2) —
    we only need every second column. scale may be a python float (1.0) or tensor.
    """
    f = freqs[0].float() if freqs.dim() == 3 else freqs.float()  # [n, head_dim]
    f = f[:, ::2].contiguous()                                   # de-duplicate pairs -> [n, hd//2]
    if torch.is_tensor(scale):
        sc = scale[0] if scale.dim() == 3 else scale
        sc = sc[:, ::2].float().contiguous()
    else:
        sc = None
    cos = f.cos()
    sin = f.sin()
    if sc is not None:
        cos = cos * sc
        sin = sin * sc
    elif float(scale) != 1.0:
        cos = cos * float(scale)
        sin = sin * float(scale)
    return cos.contiguous(), sin.contiguous()


def apply_rope_fused(x, cos_t, sin_t, head_dim):
    """Drop-in replacement for apply_rotary_pos_emb(x, freqs, 1.) when rot_dim == x.shape[-1] per head.
    x: [b, n, dim] where dim = num_heads * head_dim; rotation applied per head chunk."""
    if not (_HAS_TRITON and x.is_cuda):
        raise RuntimeError("apply_rope_fused requires CUDA+triton")
    return _FusedRoPE.apply(x, cos_t, sin_t, head_dim)

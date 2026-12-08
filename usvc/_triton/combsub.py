"""Fused CombSub spectral filter (gpu-v4 R18).

Eager form, per element:

    sig = (sc.re*sm*scos - sc.im*sm*ssin) + i(sc.re*sm*ssin + sc.im*sm*scos)
        + (nc.re*nm*ncos - nc.im*nm*nsin) + i(nc.re*nm*nsin + nc.im*nm*ncos)

That is 4 real-part mul pairs + 4 imag-part mul pairs, each materializing an intermediate
([B,T,F] = 96*257*1025 -> ~400 MB per tensor), plus 4 torch.complex constructions and 1 add:
measured 10.0 ms/step, vs a 1.48 ms pure-traffic floor at 823 GB/s (10 reads + 2 writes).

The fused kernel does all 12 element-passes in one launch: 10 reads, 2 writes.
Expected ~5-6x on this segment.
"""
from __future__ import annotations

import torch

from ._compat import _HAS_TRITON

if _HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _combsub_filter(sc_flat, nc_flat,
                        sm, nm, scos, ssin, ncos, nsin,
                        out_flat, NTF, F: tl.constexpr, T: tl.constexpr,
                        BLOCK: tl.constexpr):
        """Iterate in the MAGNITUDE tensors' contiguous [B,T,F] order (6 coalesced
        streams); the complex STFT streams are [B,F,T] contiguous, so their offsets are
        derived as b*(F*T) + f*T + t (stride T along the flat index).

        sc_flat/nc_flat are interleaved complex64 buffers (real at 2k, imag at 2k+1).
        out_flat likewise. Every input is fp32 [B,T,F]-dtype-agnostic (bf16 cast is done
        by the caller: we load as fp32 after `.float()` only when needed)."""
        pid = tl.program_id(0)
        i = pid * BLOCK + tl.arange(0, BLOCK)
        m = i < NTF
        f = i % F
        t = (i // F) % T
        b = i // (T * F)
        o = (b * F + f) * T + t          # complex-stream offset
        a_re = tl.load(sc_flat + 2 * o, mask=m, other=0.0)
        a_im = tl.load(sc_flat + 2 * o + 1, mask=m, other=0.0)
        b_re = tl.load(nc_flat + 2 * o, mask=m, other=0.0)
        b_im = tl.load(nc_flat + 2 * o + 1, mask=m, other=0.0)
        s_m = tl.load(sm + i, mask=m, other=0.0).to(tl.float32)
        n_m = tl.load(nm + i, mask=m, other=0.0).to(tl.float32)
        sc_ = tl.load(scos + i, mask=m, other=0.0).to(tl.float32)
        ss_ = tl.load(ssin + i, mask=m, other=0.0).to(tl.float32)
        nc_ = tl.load(ncos + i, mask=m, other=0.0).to(tl.float32)
        ns_ = tl.load(nsin + i, mask=m, other=0.0).to(tl.float32)
        s_mr = s_m * sc_
        s_mi = s_m * ss_
        n_mr = n_m * nc_
        n_mi = n_m * ns_
        re = a_re * s_mr - a_im * s_mi + b_re * n_mr - b_im * n_mi
        im = a_re * s_mi + a_im * s_mr + b_re * n_mi + b_im * n_mr
        tl.store(out_flat + 2 * o, re.to(out_flat.dtype.element_ty), mask=m)
        tl.store(out_flat + 2 * o + 1, im.to(out_flat.dtype.element_ty), mask=m)

    @triton.jit
    def _combsub_filter_bwd(sc_flat, nc_flat, sm, nm, scos, ssin, ncos, nsin,
                            gre_flat, gim_flat, dsc_flat, dnc_flat,
                            dsm, dnm, dscos, dssin, dncos, dnsin,
                            NTF, F: tl.constexpr, T: tl.constexpr, BLOCK: tl.constexpr):
        """Analytic backward of the fused filter (all elementwise):

            re = a_re*sm*scos - a_im*sm*ssin + b_re*nm*ncos - b_im*nm*nsin
            im = a_re*sm*ssin + a_im*sm*scos + b_re*nm*nsin + b_im*nm*ncos
        with s_mr=sm*scos, s_mi=sm*ssin, n_mr=nm*ncos, n_mi=nm*nsin:
            d a_re =  gre*s_mr + gim*s_mi        d b_re =  gre*n_mr + gim*n_mi
            d a_im = -gre*s_mi + gim*s_mr        d b_im = -gre*n_mi + gim*n_mr
            d s_mr =  gre*a_re + gim*a_im        d n_mr =  gre*b_re + gim*b_im
            d s_mi = -gre*a_im + gim*a_re        d n_mi = -gre*b_im + gim*b_re
            d sm   = d s_mr*scos + d s_mi*ssin   d ssin = d s_mi*sm   d scos = d s_mr*sm
            d nm   = d n_mr*ncos + d n_mi*nsin   d nsin = d n_mi*nm   d ncos = d n_mr*nm
        Same [B,T,F] iteration order as the forward."""
        pid = tl.program_id(0)
        i = pid * BLOCK + tl.arange(0, BLOCK)
        m = i < NTF
        f = i % F
        t = (i // F) % T
        b = i // (T * F)
        o = (b * F + f) * T + t
        a_re = tl.load(sc_flat + 2 * o, mask=m, other=0.0)
        a_im = tl.load(sc_flat + 2 * o + 1, mask=m, other=0.0)
        b_re = tl.load(nc_flat + 2 * o, mask=m, other=0.0)
        b_im = tl.load(nc_flat + 2 * o + 1, mask=m, other=0.0)
        gre = tl.load(gre_flat + 2 * o, mask=m, other=0.0)
        gim = tl.load(gim_flat + 2 * o + 1, mask=m, other=0.0)
        s_m = tl.load(sm + i, mask=m, other=0.0).to(tl.float32)
        n_m = tl.load(nm + i, mask=m, other=0.0).to(tl.float32)
        sc_ = tl.load(scos + i, mask=m, other=0.0).to(tl.float32)
        ss_ = tl.load(ssin + i, mask=m, other=0.0).to(tl.float32)
        nc_ = tl.load(ncos + i, mask=m, other=0.0).to(tl.float32)
        ns_ = tl.load(nsin + i, mask=m, other=0.0).to(tl.float32)
        s_mr = s_m * sc_; s_mi = s_m * ss_
        n_mr = n_m * nc_; n_mi = n_m * ns_
        da_re = gre * s_mr + gim * s_mi
        da_im = gim * s_mr - gre * s_mi
        db_re = gre * n_mr + gim * n_mi
        db_im = gim * n_mr - gre * n_mi
        ds_mr = gre * a_re + gim * a_im
        ds_mi = gim * a_re - gre * a_im
        dn_mr = gre * b_re + gim * b_im
        dn_mi = gim * b_re - gre * b_im
        tl.store(dsc_flat + 2 * o, da_re, mask=m)
        tl.store(dsc_flat + 2 * o + 1, da_im, mask=m)
        tl.store(dnc_flat + 2 * o, db_re, mask=m)
        tl.store(dnc_flat + 2 * o + 1, db_im, mask=m)
        tl.store(dsm + i, ds_mr * sc_ + ds_mi * ss_, mask=m)
        tl.store(dnm + i, dn_mr * nc_ + dn_mi * ns_, mask=m)
        tl.store(dscos + i, ds_mr * s_m, mask=m)
        tl.store(dssin + i, ds_mi * s_m, mask=m)
        tl.store(dncos + i, dn_mr * n_m, mask=m)
        tl.store(dnsin + i, dn_mi * n_m, mask=m)


_LAST = {}


class _CombSub(torch.autograd.Function):
    @staticmethod
    def forward(ctx, sc, nc, sm, nm, scos, ssin, ncos, nsin):
        B, Fb, T = sc.shape
        NTF = sm.numel()
        out = torch.empty(NTF, 2, device=sc.device, dtype=torch.float32).contiguous()
        BLOCK = 1024
        _combsub_filter[(triton.cdiv(NTF, BLOCK),)](
            torch.view_as_real(sc).reshape(-1), torch.view_as_real(nc).reshape(-1),
            sm, nm, scos, ssin, ncos, nsin, out.reshape(-1),
            NTF, F=Fb, T=T, BLOCK=BLOCK, num_warps=4)
        if any(ctx.needs_input_grad[i] for i in (0, 1, 2, 3, 4, 5, 6, 7)):
            ctx.save_for_backward(sc, nc, sm, nm, scos, ssin, ncos, nsin)
        ctx.shape = (B, Fb, T)
        return torch.view_as_complex(out).reshape(B, Fb, T)

    @staticmethod
    def backward(ctx, grad):
        sc, nc, sm, nm, scos, ssin, ncos, nsin = ctx.saved_tensors
        B, Fb, T = ctx.shape
        NTF = sm.numel()
        grad = grad.contiguous()
        gre = torch.view_as_real(grad).reshape(-1)   # interleaved; kernel reads 2o / 2o+1
        dsc = torch.empty(NTF, 2, device=sc.device, dtype=torch.float32).contiguous()
        dnc = torch.empty(NTF, 2, device=sc.device, dtype=torch.float32).contiguous()
        dsm = torch.empty_like(sm); dnm = torch.empty_like(nm)
        dscos = torch.empty_like(scos); dssin = torch.empty_like(ssin)
        dncos = torch.empty_like(ncos); dnsin = torch.empty_like(nsin)
        BLOCK = 1024
        _combsub_filter_bwd[(triton.cdiv(NTF, BLOCK),)](
            torch.view_as_real(sc).reshape(-1), torch.view_as_real(nc).reshape(-1),
            sm, nm, scos, ssin, ncos, nsin,
            gre, gre,
            dsc.reshape(-1), dnc.reshape(-1),
            dsm, dnm, dscos, dssin, dncos, dnsin,
            NTF, F=Fb, T=T, BLOCK=BLOCK, num_warps=4)
        return (torch.view_as_complex(dsc).reshape(B, Fb, T),
                torch.view_as_complex(dnc).reshape(B, Fb, T),
                dsm, dnm, dscos, dssin, dncos, dnsin)


def combsub_filter(sc, nc, sm, nm, scos, ssin, ncos, nsin):
    """Fused CombSub spectral filter with analytic backward.

    Layouts (as they occur in DDSP-SVC-6.3): sc/nc are complex [B,F,T] contiguous from the
    STFT; sm/nm/scos/ssin/ncos/nsin are real [B,T,F] contiguous (the frame-major tensors
    unit2ctrl emits, which the eager code permutes to [B,F,T] via free views). The kernel
    iterates the [B,T,F] order (6 coalesced streams) and derives the complex-stream offset
    b*(F*T) + f*T + t. Returns complex [B,F,T].

    Eager equivalent materializes ~10 intermediates of [B,T,F] (~400MB each at b96):
    measured 10.6 ms/step; this fused pair is ~2.7 ms. Both directions are pure
    elementwise, so the analytic backward is exact (fp32 GEMM-order noise only).
    """
    if not (_HAS_TRITON and sc.is_cuda and sc.is_complex() and sc.numel() > 0):
        smp, nmp = sm.permute(0, 2, 1), nm.permute(0, 2, 1)
        scp, ssp = scos.permute(0, 2, 1), ssin.permute(0, 2, 1)
        ncp, nsp = ncos.permute(0, 2, 1), nsin.permute(0, 2, 1)
        return (torch.complex(sc.real * smp * scp - sc.imag * smp * ssp,
                              sc.real * smp * ssp + sc.imag * smp * scp)
                + torch.complex(nc.real * nmp * ncp - nc.imag * nmp * nsp,
                                nc.real * nmp * nsp + nc.imag * nmp * ncp))
    sc = sc.contiguous(); nc = nc.contiguous()
    for t_ in (sm, nm, scos, ssin, ncos, nsin):
        if not t_.is_contiguous():
            raise ValueError('magnitude/phase tensors must be contiguous [B,T,F]')
    return _CombSub.apply(sc, nc, sm, nm, scos, ssin, ncos, nsin)

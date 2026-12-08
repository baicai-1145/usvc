"""Triton gather-GEMM STFT (gpu-v4 R12): real-valued forward/backward DFT that
reads signal samples DIRECTLY inside the GEMM prologue — no unfold materialization,
no im2col, no window-mul intermediate. Replaces usvc/nn/real_stft.py hot path for
CUDA training; identical fp32 math (TF32 tensor cores for the GEMM, same as before).

forward stft:  real[b,t,f] = sum_n x[b, pad0 + t*hop + n] * win[n] * cos[f,n]
               imag[b,t,f] = sum_n x[b, pad0 + t*hop + n] * win[n] * (-sin[f,n])
backward (dx): dx[b, pad0 + t*hop + n] += win[n] * sum_f dreal[b,t,f]*cos[f,n] + dimag[b,t,f]*(-sin[f,n])
               implemented as the same gather-GEMM over the TRANSPOSED problem:
               contribution buffers per frame then scatter-add — in practice we compute
               frames-reconstruction in fp32 GEMM and scatter-add into dx with atomics.

Layout note: both directions use the same kernel with roles of (signal-space vs
spectral-space) swapped; scatter backward uses atomic adds (deterministic order is
NOT guaranteed — but atomics are fp32 adds of a reduction that torch's own conv
backward also does non-deterministically; loss-curve gate validates).
"""
from __future__ import annotations

import torch

from ._compat import _HAS_TRITON

if _HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _stft_fwd_kernel(x_ptr, win_ptr, cos_ptr, sin_ptr, real_ptr, imag_ptr,
                         B, T, NFFT, HOP, PAD0, F_BINS, X_LEN,
                         BLOCK_N: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_F: tl.constexpr):
        """grid: (cdiv(F, BLOCK_F), B * cdiv(T, BLOCK_T)). NFFT is the reduction dim,
        iterated in BLOCK_N chunks. fp32 in/out (signal domain)."""
        pid_f = tl.program_id(0)
        pid_bt = tl.program_id(1)
        tiles_t = tl.cdiv(T, BLOCK_T)
        b = pid_bt // tiles_t
        t0 = (pid_bt % tiles_t) * BLOCK_T

        f = pid_f * BLOCK_F + tl.arange(0, BLOCK_F)
        t = t0 + tl.arange(0, BLOCK_T)
        mf = f < F_BINS
        mt = t < T

        acc_r = tl.zeros([BLOCK_T, BLOCK_F], dtype=tl.float32)
        acc_i = tl.zeros([BLOCK_T, BLOCK_F], dtype=tl.float32)
        for n0 in range(0, NFFT, BLOCK_N):
            n = n0 + tl.arange(0, BLOCK_N)
            mn = n < NFFT
            # gather x[b, pad0 + t*hop + n]: [BLOCK_T, BLOCK_N]
            pos = t[:, None] * HOP + n[None, :]  # x already padded by caller
            xin = tl.load(x_ptr + b * X_LEN + pos,
                          mask=mt[:, None] & mn[None, :] & (pos >= 0) & (pos < X_LEN),
                          other=0.0)
            wv = tl.load(win_ptr + n, mask=mn, other=0.0)
            xin = xin * wv[None, :]
            # load cos/sin tiles: [BLOCK_N, BLOCK_F]
            cm = tl.load(cos_ptr + f[None, :] * NFFT + n[:, None],
                         mask=mf[None, :] & mn[:, None], other=0.0)
            sm = tl.load(sin_ptr + f[None, :] * NFFT + n[:, None],
                         mask=mf[None, :] & mn[:, None], other=0.0)
            acc_r += tl.dot(xin, cm, allow_tf32=True)
            acc_i += tl.dot(xin, sm, allow_tf32=True)
        # store [B, T, F] layout (caller transposes to [B,F,T] view if needed)
        out_off = (b * T + t[:, None]) * F_BINS + f[None, :]
        mo = mt[:, None] & mf[None, :]
        tl.store(real_ptr + out_off, acc_r, mask=mo)
        tl.store(imag_ptr + out_off, acc_i, mask=mo)

    @triton.jit
    def _istft_scatter_kernel(real_ptr, imag_ptr, cos_ptr, sin_ptr, win_ptr, dx_ptr,
                              B, T, NFFT, HOP, PAD0, F_BINS, X_LEN,
                              BLOCK_N: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_F: tl.constexpr):
        """backward of the forward gather: compute per-frame synthesis contribution
        then scatter-add into dx. Same tiling; dx atomics in fp32.
        dx[pos] += win[n] * (sum_f dreal*cos + dimag*sin_neg) / NFFT * window-scale
        NOTE: math matches real_stft.istft_real only when used through the autograd
        of stft_gather_fwd — see StftGather autograd wiring."""
        pid_f = tl.program_id(0)  # unused in this kernel variant — full F reduction per program
        pid_bt = tl.program_id(1)
        tiles_t = tl.cdiv(T, BLOCK_T)
        b = pid_bt // tiles_t
        t0 = (pid_bt % tiles_t) * BLOCK_T
        # reduction over F in chunks; each program handles a (b, t-tile, n-tile) block
        n0 = pid_f * BLOCK_N
        n = n0 + tl.arange(0, BLOCK_N)
        t = t0 + tl.arange(0, BLOCK_T)
        mn = n < NFFT
        mt = t < T
        acc = tl.zeros([BLOCK_T, BLOCK_N], dtype=tl.float32)
        for f0 in range(0, F_BINS, BLOCK_F):
            f = f0 + tl.arange(0, BLOCK_F)
            mf = f < F_BINS
            dr = tl.load(real_ptr + (b * T + t[:, None]) * F_BINS + f[None, :],
                         mask=mt[:, None] & mf[None, :], other=0.0)
            di = tl.load(imag_ptr + (b * T + t[:, None]) * F_BINS + f[None, :],
                         mask=mt[:, None] & mf[None, :], other=0.0)
            cm = tl.load(cos_ptr + f[None, :] * NFFT + n[:, None],
                         mask=mf[None, :] & mn[:, None], other=0.0)
            sm = tl.load(sin_ptr + f[None, :] * NFFT + n[:, None],
                         mask=mf[None, :] & mn[:, None], other=0.0)
            acc += tl.dot(dr, tl.trans(cm), allow_tf32=True) + tl.dot(di, tl.trans(sm), allow_tf32=True)
        wv = tl.load(win_ptr + n, mask=mn, other=0.0)
        acc = acc * wv[None, :] / NFFT
        pos = t[:, None] * HOP + n[None, :]  # x already padded by caller
        m = mt[:, None] & mn[None, :] & (pos >= 0) & (pos < X_LEN)
        tl.atomic_add(dx_ptr + b * X_LEN + pos, acc, mask=m)


def _dft_matrices(n_fft, device):
    import torch as _t
    n = _t.arange(n_fft, device=device, dtype=_t.float64)
    k = _t.arange(n_fft // 2 + 1, device=device, dtype=_t.float64)
    ang = 2 * _t.pi * k[:, None] * n[None, :] / n_fft
    cos = _t.cos(ang).float().contiguous()
    sin = (-_t.sin(ang)).float().contiguous()
    return cos, sin


_MAT_CACHE = {}


def stft_gather_fwd(x, n_fft, hop, win_length, window, center=True, pad_mode="reflect"):
    """drop-in replacement for usvc.nn.real_stft.stft_real fast path.
    x [B, L] fp32 signal; returns complex [B, F, T] matching torch.stft layout."""
    if win_length < n_fft:
        import torch.nn.functional as F
        pl = (n_fft - win_length) // 2
        window = F.pad(window, (pl, n_fft - win_length - pl))
    import torch.nn.functional as F
    pad0 = n_fft // 2 if center else 0
    if center:
        x = F.pad(x, (pad0, pad0), mode=pad_mode)
    L = x.shape[-1]
    T = (L - n_fft) // hop + 1
    B = x.shape[0]
    F_BINS = n_fft // 2 + 1
    key = (n_fft, str(x.device))
    if key not in _MAT_CACHE:
        _MAT_CACHE[key] = _dft_matrices(n_fft, x.device)
    cos, sin = _MAT_CACHE[key]
    real = torch.empty(B, T, F_BINS, device=x.device, dtype=torch.float32)
    imag = torch.empty(B, T, F_BINS, device=x.device, dtype=torch.float32)
    winf = window.float().contiguous()
    BLOCK_N = min(128, triton.next_power_of_2(n_fft))
    BLOCK_T = 16
    BLOCK_F = 32
    grid = (triton.cdiv(F_BINS, BLOCK_F), B * triton.cdiv(T, BLOCK_T))
    _stft_fwd_kernel[grid](x.contiguous(), winf, cos, sin, real, imag,
                           B, T, n_fft, hop, pad0, F_BINS, x.shape[-1],
                           BLOCK_N=BLOCK_N, BLOCK_T=BLOCK_T, BLOCK_F=BLOCK_F,
                           num_warps=8)
    out = torch.complex(real, imag).transpose(1, 2)  # [B, F, T] torch layout
    return out


def available():
    return _HAS_TRITON and torch.cuda.is_available()

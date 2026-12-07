"""Pure-torch batched GPU polyphase resampler — bitwise-faithful replication of
torchaudio.functional.resample (sinc_interp_hann, lowpass_filter_width=6,
rolloff=0.99), with no torchaudio import (Windows/portable by construction).

The whole padded batch resamples in ONE conv1d: kernel bank [up, 1, K],
stride=down, exactly the torchaudio formulation. Numerical equivalence is
guarded by tests/test_resample.py against torchaudio as oracle.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

_CACHE: dict = {}


def _kernel(orig_freq: int, new_freq: int, lowpass_filter_width: int = 6,
            rolloff: float = 0.99, device="cpu", dtype=torch.float32):
    """torchaudio _get_sinc_resample_kernel replicated (sinc_interp_hann)."""
    key = (orig_freq, new_freq, lowpass_filter_width, str(device), dtype)
    hit = _CACHE.get(key)
    if hit is not None:
        return hit
    gcd = math.gcd(orig_freq, new_freq)
    o, n = orig_freq // gcd, new_freq // gcd  # stride / phase count
    base_freq = min(o, n) * rolloff
    width = math.ceil(lowpass_filter_width * o / base_freq)
    idx = torch.arange(-width, width + o, dtype=torch.float64, device=device)[None, None] / o
    t = torch.arange(0, -n, -1, dtype=torch.float64, device=device)[:, None, None] / n + idx
    t *= base_freq
    t = t.clamp_(-lowpass_filter_width, lowpass_filter_width)
    window = torch.cos(t * math.pi / lowpass_filter_width / 2) ** 2
    t *= math.pi
    scale = base_freq / o
    kernels = torch.where(t == 0, torch.tensor(1.0, dtype=t.dtype, device=device), t.sin() / t)
    kernels = (kernels * window * scale).to(dtype)  # [n, 1, K]
    ent = (kernels, width, o, n)
    _CACHE[key] = ent
    return ent


def resample_batch(wavs: torch.Tensor, lens, orig_sr: int, new_sr: int,
                   out_lens: list | None = None):
    """wavs [B, Lmax] fp32 CUDA -> (resampled [B, Mmax], out_lens).

    Bitwise-equivalent to per-clip torchaudio resample on interior samples;
    the zero-padded tail beyond each item's true length is garbage (trimmed by
    out_lens downstream), same as any padded-batch computation.
    """
    if orig_sr == new_sr:
        return wavs, [int(n) for n in lens]
    kernels, width, o, n = _kernel(orig_sr, new_sr, device=wavs.device, dtype=wavs.dtype)
    x = F.pad(wavs, (width, width + o))
    y = F.conv1d(x.unsqueeze(1), kernels, stride=o)  # [B, n, T']
    B, P, Tp = y.shape
    y = y.transpose(1, 2).reshape(B, -1)  # phase-interleaved, torchaudio order
    if out_lens is None:
        out_lens = [int(math.ceil(int(n_in) * new_sr / orig_sr)) for n_in in lens]
    mmax = max(out_lens) if out_lens else 0
    return y[:, :mmax].contiguous(), out_lens

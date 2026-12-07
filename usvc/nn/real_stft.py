"""Capture-safe real-valued STFT/iSTFT for CUDA-graph training & inference.

torch.stft(..., return_complex=True) / torch.istft are NOT CUDA-graph capture safe
(cuFFT plan management performs capture-invalidating operations, verified on
torch 2.13/cu13). This module reimplements them as pure matmul/conv1d real-valued
ops — mathematically the SAME transform (the DFT is linear), which is exactly
what the capture verifier checks numerically downstream.

Design:
- forward matrix W[n_fft//2+1, n_fft] complex -> two real matrices (cos/sin parts).
  x_frames [B, T_frames, n_fft] @ W.T -> real/imag [B, T, F]. Unfolded framing
  matches torch.stft(center=True, pad_mode=...) exactly.
- inverse: x_hat_frames = real @ cosT + imag @ sinT (iDFT without the 1/nfft scale
  folded exactly like torch), then overlap-add with the window squared — replicating
  torch.istft's NOLA normalization.
- everything is fp32 tensor-core matmul (TF32 path) — memory/compute trivial at
  audio frame rates, and fully capturable.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

_CACHE: dict = {}


def _dft_matrices(n_fft: int, device, dtype=torch.float32):
    key = (n_fft, str(device), dtype)
    if key not in _CACHE:
        n = torch.arange(n_fft, device=device, dtype=torch.float64)
        k = torch.arange(n_fft // 2 + 1, device=device, dtype=torch.float64)
        # torch.stft uses exp(-2pi i k n / N) (forward, negative sign)
        ang = 2 * torch.pi * k[:, None] * n[None, :] / n_fft
        cos = torch.cos(ang).to(dtype)   # [F, N]
        sin = (-torch.sin(ang)).to(dtype)  # [F, N] negative sign for forward
        _CACHE[key] = (cos.contiguous(), sin.contiguous())
    return _CACHE[key]


def _frame(x: torch.Tensor, n_fft: int, hop: int, win: int, center: bool, pad_mode: str, window: torch.Tensor):
    """Replicate torch.stft framing: center=True pads n_fft//2 both sides."""
    if center:
        x = F.pad(x, (n_fft // 2, n_fft // 2), mode=pad_mode)
    # frames [B, T, N] via unfold
    frames = x.unfold(-1, n_fft, hop)  # [B, T, n_fft]
    return frames * window


def stft_real(x: torch.Tensor, n_fft: int, hop_length: int, win_length: int,
              window: torch.Tensor, center: bool = True, pad_mode: str = "reflect"):
    """Real-valued torch.stft replacement. Returns complex tensor [B, F, T] with the
    same values as torch.stft(return_complex=True) (up to fp32 rounding differences)."""
    if win_length < n_fft:
        # torch zero-pads the window to n_fft symmetrically
        pl = (n_fft - win_length) // 2
        window = F.pad(window, (pl, n_fft - win_length - pl))
    if x.dim() == 1:
        x = x.unsqueeze(0)
    # precision-sensitive transform: force fp32 end-to-end regardless of autocast
    # (matmul autocast would otherwise demote operands to bf16/fp16 and the DFT
    # matrices are fp32 — dtype mismatch + precision loss).
    with torch.autocast("cuda", enabled=False):
        cos, sin = _dft_matrices(n_fft, x.device, torch.float32)
        frames = _frame(x.float(), n_fft, hop_length, win_length, center, pad_mode, window.float())  # [B, T, N]
        real = torch.matmul(frames, cos.t())  # [B, T, F]
        imag = torch.matmul(frames, sin.t())
    out = torch.complex(real, imag).transpose(1, 2)  # [B, F, T]
    return out


def istft_real(spec: torch.Tensor, n_fft: int, hop_length: int, win_length: int,
               window: torch.Tensor, center: bool = True, length: int | None = None):
    """Real-valued torch.istft replacement (complex in [B, F, T], real signal out).
    Implements iDFT + overlap-add with window-sum-square normalization, same as torch."""
    if win_length < n_fft:
        pl = (n_fft - win_length) // 2
        window = F.pad(window, (pl, n_fft - win_length - pl))
    B, Fb, T = spec.shape
    cos, sin = _dft_matrices(n_fft, spec.device, torch.float32)
    # inverse DFT: x[n] = (1/N) sum_k X[k] exp(+2pi i k n / N); exploiting conjugate
    # symmetry torch stores only the positive half. Reconstruction of real signal:
    # x = (1/N) [ X0 + 2 * sum_{k=1}^{N/2-1} Re(Xk e^{iθ}) + X_{N/2}(-1)^n ]
    # implement directly with the full matrix using mirrored spectrum for exactness.
    spec_tc = spec.transpose(1, 2)  # [B, T, F]
    real, imag = spec_tc.real.float(), spec_tc.imag.float()
    # synthesis of the real signal from the half spectrum:
    #   x[n] = (1/N) [ X0 + X_{N/2}(-1)^n + 2 sum_{k=1}^{N/2-1} Re(X_k e^{+iθ_kn}) ]
    # Re(X e^{+iθ}) = real*cos(θ) - imag*sin(θ). The forward matrix stored
    # sin_fwd = -sin(θ), so sin(+θ) = -sin_fwd. Bin weights: 1 at DC/Nyquist, 2 else.
    scale = torch.ones(n_fft // 2 + 1, device=spec.device, dtype=torch.float32)
    if n_fft % 2 == 0:
        scale[1:-1] = 2.0
    else:
        scale[1:] = 2.0
    real = real * scale
    imag = imag * scale
    # cos: [F, N] — real @ cos gives [B, T, N]; sin(+θ) = -sin where sin is the forward matrix
    with torch.autocast("cuda", enabled=False):
        frames = (torch.matmul(real.float(), cos) + torch.matmul(imag.float(), sin)) / n_fft
    # torch.istft DOES re-apply the window at synthesis and normalizes by the
    # overlap-added squared-window envelope (verified empirically against
    # torch.istft: irfft-frame x window -> OLA -> / sum(win^2) reproduces
    # torch.istft bit-for-bit at fp32 rounding level).
    frames = frames * window.float()
    # overlap-add: fold back into signal of length (T-1)*hop + n_fft
    out_len = (T - 1) * hop_length + n_fft
    sig = torch.zeros(B, out_len, device=spec.device, dtype=torch.float32)
    wss = torch.zeros(out_len, device=spec.device, dtype=torch.float32)
    win_sq = (window.float() ** 2)
    idx = torch.arange(n_fft, device=spec.device)
    for t in range(T):
        s = t * hop_length
        sig[:, s:s + n_fft] += frames[:, t]
        wss[s:s + n_fft] += win_sq
    wss = torch.clamp(wss, min=1e-8)
    sig = sig / wss
    if center:
        sig = sig[:, n_fft // 2: -(n_fft // 2)]
    if length is not None:
        if sig.shape[-1] > length:
            sig = sig[:, :length]
        elif sig.shape[-1] < length:
            sig = F.pad(sig, (0, length - sig.shape[-1]))
    return sig

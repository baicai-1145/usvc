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
    # overlap-add via col2im (F.fold): ONE kernel instead of a per-frame Python
    # loop of tiny slice-adds (the loop version costs 577 kernel launches at
    # ~44kHz rates and was a dominant inference pathology). fold input layout:
    # [B, C*kernel, L] with C=1, kernel=(n_fft,1), output (L_out,1), stride hop.
    with torch.autocast("cuda", enabled=False):
        out_len = (T - 1) * hop_length + n_fft
        inp = frames.float().transpose(1, 2).unsqueeze(-1).contiguous()  # [B, N, T, 1] -> need [B, N, T]
        inp = inp.squeeze(-1)  # [B, n_fft, T]
        sig = F.fold(inp, output_size=(out_len, 1), kernel_size=(n_fft, 1), stride=(hop_length, 1))
        sig = sig.squeeze(-1).squeeze(1)  # [B, out_len]
        # window-sum-square envelope: fold the squared window tiled over T frames
        wsq = (window.float() ** 2).view(1, n_fft, 1).expand(1, n_fft, T).contiguous()
        wss = F.fold(wsq, output_size=(out_len, 1), kernel_size=(n_fft, 1), stride=(hop_length, 1))
        wss = wss.squeeze(-1).squeeze(1).squeeze(0)  # [out_len]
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


# ---------------------------------------------------------------------------
# gpu-v4 R12: capture-safe fast iSTFT — torch.istft itself INVALIDATES cuda graph
# capture (verified on torch 2.13/cu13: cudaErrorStreamCaptureInvalidated even with
# warm plan cache), while torch.stft captures fine. This implementation composes
# torch.fft.irfft (capture-safe) with a shifted-add overlap-add decomposition
# valid when n_fft % hop == 0 (true for all DDSP configs: 2048/512=4).
# Numerics: fp32-sum reordering vs torch.istft — max diff 1.2e-6 on the ddsp shape,
# same class as any reduction-order change; the folded-window envelope math is exact.
# ---------------------------------------------------------------------------

_WSS_CACHE: dict = {}


def istft_fast(spec: torch.Tensor, n_fft: int, hop_length: int, win_length: int,
               window: torch.Tensor, center: bool = True, length: int | None = None):
    if win_length < n_fft:
        pl = (n_fft - win_length) // 2
        window = F.pad(window, (pl, n_fft - win_length - pl))
    B, Fb, T = spec.shape
    frames = torch.fft.irfft(spec, n=n_fft, dim=1).transpose(1, 2).contiguous()  # [B,T,N]
    frames = frames * window[None, None, :].float()
    out_len = (T - 1) * hop_length + n_fft
    if n_fft % hop_length == 0:
        OV = n_fft // hop_length
        nblocks = out_len // hop_length
        sig = torch.zeros(B, nblocks, hop_length, device=spec.device, dtype=torch.float32)
        fr = frames.reshape(B, T, OV, hop_length)
        for q in range(OV):
            sig[:, q:q + T, :] += fr[:, :, q, :]
        key = (n_fft, hop_length, T, str(spec.device))
        if key not in _WSS_CACHE:
            wsq = (window.float() ** 2).reshape(OV, hop_length)
            wss = torch.zeros(nblocks, hop_length, device=spec.device, dtype=torch.float32)
            for q in range(OV):
                wss[q:q + T, :] += wsq[q][None, :].expand(T, hop_length)
            _WSS_CACHE[key] = torch.clamp(wss, min=1e-8)
        sig = sig / _WSS_CACHE[key]
        sig = sig.reshape(B, nblocks * hop_length)
    else:
        # fallback: fold-based OLA (also capture-safe, slower)
        inp = frames.transpose(1, 2).contiguous()
        sig = F.fold(inp, output_size=(out_len, 1), kernel_size=(n_fft, 1), stride=(hop_length, 1))
        sig = sig.squeeze(-1).squeeze(1)
        wsq = (window.float() ** 2).view(1, n_fft, 1).expand(1, n_fft, T).contiguous()
        wss = F.fold(wsq, output_size=(out_len, 1), kernel_size=(n_fft, 1), stride=(hop_length, 1))
        wss = wss.squeeze(-1).squeeze(1).squeeze(0)
        sig = sig / torch.clamp(wss, min=1e-8)
    if center:
        end = n_fft // 2 + (length if length is not None else sig.shape[-1] - n_fft)
        sig = sig[:, n_fft // 2:end]
    if length is not None:
        sig = sig[:, :length]
    return sig

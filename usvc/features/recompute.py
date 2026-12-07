"""Recompute dropped (never-stored) features from the packed audio — numpy/torch
only, exactly what ``bench_mlx_preprocess.py verify`` uses to prove the
recompute path is lossless.

Phase-1 stores only units + f0 because mel/spec/rms are functions of the *same*
packed source audio and cost one batched STFT to reproduce. This module is the
single source of truth for how that reproduction is done; the numbers (verify
gates) live in benchmarks/results/mlx_v2/.
"""
from __future__ import annotations

import numpy as np
import torch

from ..io.audio import frame_len_for

__all__ = ["mel_from_wav", "rms_from_wav", "spec_from_wav", "nvstft_pad_np"]


def nvstft_pad_np(wav: torch.Tensor, win_length: int, hop: int) -> torch.Tensor:
    """nvSTFT center=False pad (mirror of usvc/features/mel.nvstft_pad)."""
    L = wav.shape[-1]
    pad_left = (win_length - hop) // 2
    pad_right = max((win_length - hop + 1) // 2, win_length - L - pad_left)
    import torch.nn.functional as F
    if pad_left < L:
        return F.pad(wav, (pad_left, pad_right), mode="reflect")
    pad = F.pad(wav, (0, L - pad_left), mode="constant")  # degenerate clip
    pad = F.pad(pad, (0, pad_right), mode="reflect") if False else pad
    if pad_left + pad_right > 0:
        wav = F.pad(wav, (pad_left, 0), mode="constant")
        wav = F.pad(wav, (0, pad_right), mode="constant")
        return wav
    return wav


def _hann(win_length: int, device) -> torch.Tensor:
    n = torch.arange(win_length, device=device)
    return 0.5 - 0.5 * torch.cos(2 * torch.pi * n / win_length)


def _mel_basis(sr: int, n_fft: int, n_mels: int, fmin: float, fmax: float | None) -> torch.Tensor:
    import librosa
    b = librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax)
    return torch.from_numpy(b.astype(np.float32))


def _stft_mag(wav: torch.Tensor, n_fft: int, hop: int, win_length: int, window):
    padded = nvstft_pad_np(wav, win_length, hop)
    frames = padded.unfold(0, win_length, hop) * window
    spec = torch.fft.rfft(frames, n=n_fft)
    re, im = spec.real, spec.imag
    return torch.sqrt(re * re + im * im + 1e-9).T  # [T, n_fft//2+1]


def spec_from_wav(wav: torch.Tensor, *, sr: int, hop: int, n_fft: int = 2048,
                  win_length: int = 2048) -> torch.Tensor:
    """[T, n_fft//2+1] magnitude on the nvSTFT center=False grid."""
    window = _hann(win_length, wav.device)
    return _stft_mag(wav, n_fft, hop, win_length, window)


def mel_from_wav(wav: torch.Tensor, *, sr: int, hop: int, n_fft: int = 2048,
                 win_length: int = 2048, n_mels: int = 128, fmin: float = 40.0,
                 fmax: float = 16000.0) -> torch.Tensor:
    """log-mel [T, n_mels]; same filterbank as usvc/features/mel.MelExtractor."""
    window = _hann(win_length, wav.device)
    spec = _stft_mag(wav, n_fft, hop, win_length, window)  # [T, F]
    basis = _mel_basis(sr, n_fft, n_mels, fmin, fmax).to(wav.device)
    mel = spec @ basis.T
    return torch.log(torch.clamp(mel, min=1e-5))


def rms_from_wav(wav: torch.Tensor, *, sr: int, hop: int,
                 win_length: int = 2048) -> torch.Tensor:
    """Windowed mean power [T] on the nvSTFT grid (identical to RmsExtractor)."""
    padded = nvstft_pad_np(wav, win_length, hop)
    n_frames = max(1, frame_len_for(wav.shape[0], hop))
    frames = padded.unfold(0, win_length, hop)[:n_frames]
    return torch.sqrt((frames * frames).mean(dim=1) + 1e-9)

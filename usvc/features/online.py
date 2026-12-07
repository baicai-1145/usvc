"""Online GPU feature computation for training (Phase 1).

When the packed dataset stores only audio + f0 + units, spec/mel/rms are computed
on-GPU per batch from the raw waveform — mathematically the same nvSTFT grid as
the offline extractors (usvc/features/mel.py|spec.py|rms.py):

  pad_left = (win - hop) // 2, pad_right = (win - hop + 1) // 2   (reflect)
  frame count T = (L - hop) // hop + 1                            (center=False)

Boundary semantics: interior frames are bit-identical to the offline per-clip
extractors. Tail frames of clips shorter than the batch-max length differ in the
zero-padded tail region (reflect cannot cross the batch padding) — this affects
only frames fully inside another clip's padding, which are trimmed away by the
per-item frame count, plus the last partial-window frames whose offline
reflect-pad content is replaced by zeros. Downstream quality is gated by the
training-loss comparison, not bitwise equality (Leader Phase-1 ruling); the
exact stored path remains available by storing the features.

All functions take the padded batch wav [B, L] plus per-item sample lengths and
return padded frame-first tensors + per-item valid frame counts.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from ..io.audio import frame_len_for

_BASIS_CACHE: dict = {}
_HANN_CACHE: dict = {}


def _hann(win, device):
    key = (win, str(device))
    if key not in _HANN_CACHE:
        _HANN_CACHE[key] = torch.hann_window(win, device=device)
    return _HANN_CACHE[key]


def _mel_basis(sr, n_fft, n_mels, fmin, fmax, device, dtype=torch.float32):
    key = (sr, n_fft, n_mels, fmin, fmax, str(device), dtype)
    if key not in _BASIS_CACHE:
        import librosa
        b = torch.from_numpy(
            librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax)
        ).to(device=device, dtype=dtype)
        _BASIS_CACHE[key] = b
    return _BASIS_CACHE[key]


def _nvstft_pad_both(wav: torch.Tensor, win: int, hop: int) -> torch.Tensor:
    """[B, L] -> [B, L+pl+pr] with the nvSTFT center=False pad amounts.
    Left pad is exact reflect; right pad is reflect within the padded batch
    (zeros beyond each item's true end — see module docstring)."""
    pl = (win - hop) // 2
    pr = (win - hop + 1) // 2
    # single-sided pads first so reflect never sees a zero-length interior
    x = wav.unsqueeze(1)  # reflect pad needs [B, 1, L]
    x = F.pad(x, (pl, 0), mode="reflect")
    x = F.pad(x, (0, pr), mode="reflect")
    return x.squeeze(1)


def _stft_mag(wav_padded: torch.Tensor, n_fft: int, win: int, hop: int) -> torch.Tensor:
    # STFT is precision-sensitive (and autocast would otherwise demote it to the
    # experimental ComplexHalf path under fp16 AMP): force fp32 compute exactly
    # like the offline extractor, regardless of the surrounding autocast state.
    with torch.autocast("cuda", enabled=False):
        spec = torch.stft(wav_padded.float(), n_fft=n_fft, hop_length=hop, win_length=win,
                          window=_hann(win, wav_padded.device), center=False,
                          pad_mode="reflect", return_complex=True)
    return torch.sqrt(spec.real ** 2 + spec.imag ** 2 + 1e-6)  # [B, F, T]


def frame_counts(wav_lens, hop) -> list[int]:
    return [frame_len_for(int(n), hop) for n in wav_lens]


def online_spec(wav: torch.Tensor, wav_lens, n_fft: int, win: int, hop: int):
    """padded wav [B, L] -> (mag [B, Tmax, n_fft//2+1] frames-first, counts list)."""
    x = _nvstft_pad_both(wav, win, hop)
    mag = _stft_mag(x, n_fft, win, hop)
    counts = frame_counts(wav_lens, hop)
    tmax = max(counts) if counts else mag.shape[-1]
    return mag[:, :, :tmax].transpose(1, 2).contiguous(), counts


def online_mel(wav: torch.Tensor, wav_lens, n_fft: int, win: int, hop: int,
               n_mels: int, sr: int, fmin: float, fmax, device=None):
    """padded wav [B, L] -> (log-mel [B, Tmax, n_mels] frames-first, counts).

    Mirrors MelExtractor.extract (keyshift=0): log(clamp(basis @ |stft|, 1e-5)).T
    """
    x = _nvstft_pad_both(wav, win, hop)
    mag = _stft_mag(x, n_fft, win, hop)
    basis = _mel_basis(sr, n_fft, n_mels, fmin, fmax, wav.device)
    mel = torch.log(torch.clamp(basis @ mag, min=1e-5))  # [B, n_mels, T]
    counts = frame_counts(wav_lens, hop)
    tmax = max(counts) if counts else mel.shape[-1]
    return mel[:, :, :tmax].transpose(1, 2).contiguous(), counts


def online_rms(wav: torch.Tensor, wav_lens, win: int, hop: int):
    """padded wav [B, L] -> (rms [B, Tmax], counts). Mirrors RmsExtractor."""
    x = _nvstft_pad_both(wav, win, hop)
    counts = frame_counts(wav_lens, hop)
    tmax = max(counts) if counts else 1
    framed = x.unfold(-1, win, hop)[:, :tmax]  # [B, T, win]
    rms = torch.sqrt((framed * framed).mean(dim=-1) + 1e-9)
    return rms, counts


# ---------------- training-batch integration ----------------

def fill_online_batch(batch, *, hop: int, sr: int,
                      spec: dict | None = None, mel: dict | None = None,
                      rms_win: int | None = None, channels_first: bool = False):
    """Fill batch.mel / batch.rms in-place from batch.wav when the packed dataset
    no longer stores them (Phase-1 online layout). No-op for anything already present
    or when wav is unavailable (legacy scattered datasets keep their exact behavior).

    spec: {n_fft, win_length} -> fills batch.mel with the LINEAR magnitude spec
          (GAN posterior input; sovits/rvc store spec in the batch.mel slot).
    mel:  {n_fft, win_length, n_mels, fmin, fmax} -> fills batch.mel with log-mel
          (MelUnits-family target/condition).
    channels_first: return [B, C, T] (GAN convention) instead of [B, T, C].

    Frame slicing mirrors the offline dataset pipeline exactly: the crop window
    is batch.frame_start .. frame_start + T_units per item; uncropped items start at 0.
    Interior frames are bit-identical to the stored-feature path.
    """
    if batch.wav is None:
        return batch
    need_spec = spec is not None and batch.mel is None
    need_mel = mel is not None and batch.mel is None
    need_rms = rms_win is not None and batch.rms is None
    if not (need_spec or need_mel or need_rms):
        return batch
    # Phase-4-R2: online features are INPUTS, not part of the model — there are
    # no trainable parameters inside the STFT/mel computation. Letting autograd
    # build the graph through them wasted ~40ms/step in backward through the
    # n_fft-sized matmuls (measured: eager step 90ms with grad vs ~28ms without).
    with torch.no_grad():
        return _fill_impl(batch, hop=hop, sr=sr, spec=spec, mel=mel,
                          rms_win=rms_win, channels_first=channels_first)


def _fill_impl(batch, *, hop, sr, spec, mel, rms_win, channels_first):
    need_spec = spec is not None and batch.mel is None
    need_mel = mel is not None and batch.mel is None
    need_rms = rms_win is not None and batch.rms is None
    wav = batch.wav.float()
    lens = batch.wav_len.tolist() if batch.wav_len is not None else [wav.shape[1]] * wav.shape[0]
    starts = batch.frame_start.tolist() if batch.frame_start is not None else [0] * wav.shape[0]
    T_out = batch.units.shape[1]

    def _slice_frames(fb, counts):
        # fb [B, Tmax, C] frames-first -> per-item slice [start:start+T_out], zero-pad short
        outs = []
        for i in range(fb.shape[0]):
            t = fb[i, starts[i]:starts[i] + T_out]
            if t.shape[0] < T_out:
                t = torch.nn.functional.pad(t, [0, 0] * (t.ndim - 1) + [0, T_out - t.shape[0]])
            outs.append(t)
        return torch.stack(outs, dim=0)

    if need_spec:
        fb, counts = online_spec(wav, lens, int(spec["n_fft"]), int(spec.get("win_length", spec["n_fft"])), hop)
        out = _slice_frames(fb, counts)  # [B, T, C]
        batch.mel = out.transpose(1, 2).contiguous() if channels_first else out
    elif need_mel:
        fb, counts = online_mel(wav, lens, int(mel["n_fft"]), int(mel.get("win_length", mel["n_fft"])), hop,
                                int(mel["n_mels"]), sr, float(mel.get("fmin", 0.0)), mel.get("fmax"))
        out = _slice_frames(fb, counts)
        batch.mel = out.transpose(1, 2).contiguous() if channels_first else out
    if need_rms:
        fb, counts = online_rms(wav, lens, int(rms_win), hop)
        out = _slice_frames(fb.unsqueeze(-1), counts).squeeze(-1)  # [B, T]
        batch.rms = out
    return batch

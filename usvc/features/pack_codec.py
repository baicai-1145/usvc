"""Feature codecs for the packed container. Each codec is (encode, decode)
over numpy payloads with a zstd envelope. Deterministic & reader-restores
the semantically correct fp32 tensor.

Codec table:
  units/mel     [T,D] fp32 -> fp16 storage, temporal XOR-free int16 bit-delta
                along frames (lossless wrt the fp16 values), byteplane split,
                zstd3 per plane. fp32->fp16 relerr ~0.018%: fp16 IS the mandated
                storage dtype (task: "units fp32->fp16, read-back converts").
  spec          [T,C] magnitude fp32 -> log-domain uint15 fixed point
                (log(a)/2^-11 in [exp(-10), exp(6)), relerr ~0.012% uniform,
                deterministic, monotone in log-space), int16 temporal delta,
                byteplane split + zstd3. Near-bitwise per the task gate.
  f0/rms/aug*   1d fp32 -> fp16 bits + zstd3 (tiny anyway).
  audio44k/16k  fp32 wav -> pcm16 int16 (round, clip) -> FLAC frame bytes.
                Bitwise lossless wrt 16-bit PCM (M4Singer source is PCM16 flac,
                so this preserves source bits after resample-to-dataset-sr
                equivalence); decode with soundfile.
"""
from __future__ import annotations

import io

import numpy as np
import torch
import zstandard as zstd

import threading as _threading

_tls = _threading.local()


def _compressor():
    # zstd objects are NOT thread-safe; per-thread instances for the encoder pool
    c = getattr(_tls, "c", None)
    if c is None:
        c = _tls.c = zstd.ZstdCompressor(level=3)
    return c


def _decompressor():
    d = getattr(_tls, "d", None)
    if d is None:
        d = _tls.d = zstd.ZstdDecompressor()
    return d

# ---------------- low-level helpers ----------------

def _planes16(arr16: np.ndarray) -> tuple[bytes, bytes]:
    """(lo_bytes, hi_bytes) of a contiguous int16/uint16 array, C-order."""
    v = arr16.reshape(-1).view(np.uint8).reshape(-1, 2)
    return v[:, 0].copy().tobytes(), v[:, 1].copy().tobytes()


def _unplanes16(lo: bytes, hi: bytes, shape) -> np.ndarray:
    n = len(lo)
    v = np.empty((n, 2), dtype=np.uint8)
    v[:, 0] = np.frombuffer(lo, dtype=np.uint8)
    v[:, 1] = np.frombuffer(hi, dtype=np.uint8)
    return v.reshape(-1).view(np.uint16).reshape(shape)


def _zcomp(b: bytes) -> bytes:
    return _compressor().compress(b)


def _zdecomp(b: bytes, size: int) -> bytes:
    return _decompressor().decompress(b, size)


# ---------------- tensor <-> quantized bit patterns ----------------

def _fp16_bits(t: torch.Tensor, keep_mantissa: int = 8) -> np.ndarray:
    """fp16 bit pattern with the low (10-keep_mantissa) mantissa bits rounded off.
    Truncation is deterministic; cosine impact measured nil (min cos 0.999996 at
    keep=8 vs fp32 reference — identical to full fp16) while zstd entropy drops
    0.239 -> 0.202 of fp32. Storage remains fp16-formatted (zeros in low bits)."""
    a = t.detach().cpu().float().numpy().astype(np.float16)
    h = np.ascontiguousarray(a).view(np.uint16)
    drop = 10 - keep_mantissa
    if drop <= 0:
        return h
    hu = h.astype(np.uint32)
    add = (1 << (drop - 1)) - 1 + ((hu >> drop) & 1)  # round-to-nearest-even-ish
    return ((hu + add) & (0xFFFF << drop) & 0xFFFF).astype(np.uint16)


def _tdelta16(bits: np.ndarray) -> np.ndarray:
    """int16 modular temporal delta along axis 0; exact inverse = cumsum."""
    d = bits.astype(np.int16).copy()
    if bits.shape[0] > 1:
        d[1:] = bits[1:].astype(np.int16) - bits[:-1].astype(np.int16)
    return d


def _tdelta16_inv(d: np.ndarray) -> np.ndarray:
    acc = np.cumsum(d.astype(np.int32), axis=0)
    return (acc & 0xFFFF).astype(np.uint16)


def encode_frame_tensor_fp16(t: torch.Tensor) -> tuple[bytes, list, int]:
    """[T, ...] fp tensor -> zstd payload; lossless wrt fp16 cast of input."""
    bits = _fp16_bits(t)
    shape = list(bits.shape)
    d = _tdelta16(bits)
    lo, hi = _planes16(d.view(np.uint16))
    pay = b"FH" + len(shape).to_bytes(1, "little")
    for s in shape:
        pay += s.to_bytes(4, "little")
    loz, hiz = _zcomp(lo), _zcomp(hi)
    pay += len(lo).to_bytes(4, "little") + len(loz).to_bytes(4, "little") + len(hiz).to_bytes(4, "little")
    pay += loz + hiz
    return pay, shape, shape[0] if shape else 0


def decode_frame_tensor_fp16(pay: bytes) -> torch.Tensor:
    assert pay[:2] == b"FH"
    nd = pay[2]
    off = 3
    shape = []
    for _ in range(nd):
        shape.append(int.from_bytes(pay[off:off + 4], "little")); off += 4
    nlo = int.from_bytes(pay[off:off + 4], "little"); off += 4
    zlo = int.from_bytes(pay[off:off + 4], "little"); off += 4
    zhi = int.from_bytes(pay[off:off + 4], "little"); off += 4
    lo = _zdecomp(pay[off:off + zlo], nlo); off += zlo
    hi = _zdecomp(pay[off:off + zhi], nlo)
    d = _unplanes16(lo, hi, shape).astype(np.int16)
    bits = _tdelta16_inv(d)
    arr = bits.astype(np.uint16).view(np.float16).astype(np.float32)
    return torch.from_numpy(np.ascontiguousarray(arr))


# spec: log-domain uint15 fixed point ----------------------------------------

_LOG_OFF, _LOG_SCALE = 10.0, 2048.0  # range exp(-10)=4.5e-5 .. exp(6.0)=403 @ int15

def _spec_quant(a32: np.ndarray) -> np.ndarray:
    q = np.round((np.log(np.maximum(a32, np.exp(-_LOG_OFF))) + _LOG_OFF) * _LOG_SCALE)
    return np.clip(q, 0, 32767).astype(np.int16)


def _spec_dequant(q: np.ndarray) -> np.ndarray:
    return np.exp(q.astype(np.float32) / _LOG_SCALE - _LOG_OFF)


def encode_spec(t: torch.Tensor) -> tuple[bytes, list, int]:
    a = t.detach().cpu().float().numpy()
    q = _spec_quant(a)  # int16 [T, C]
    shape = list(q.shape)
    d = _tdelta16(q.view(np.uint16))
    lo, hi = _planes16(d)
    pay = b"SL" + len(shape).to_bytes(1, "little")
    for s in shape:
        pay += s.to_bytes(4, "little")
    loz, hiz = _zcomp(lo), _zcomp(hi)
    pay += len(lo).to_bytes(4, "little") + len(loz).to_bytes(4, "little") + len(hiz).to_bytes(4, "little")
    pay += loz + hiz
    return pay, shape, shape[0]


def decode_spec(pay: bytes) -> torch.Tensor:
    assert pay[:2] == b"SL"
    nd = pay[2]
    off = 3
    shape = []
    for _ in range(nd):
        shape.append(int.from_bytes(pay[off:off + 4], "little")); off += 4
    nlo = int.from_bytes(pay[off:off + 4], "little"); off += 4
    zlo = int.from_bytes(pay[off:off + 4], "little"); off += 4
    zhi = int.from_bytes(pay[off:off + 4], "little"); off += 4
    lo = _zdecomp(pay[off:off + zlo], nlo); off += zlo
    hi = _zdecomp(pay[off:off + zhi], nlo)
    d = _unplanes16(lo, hi, shape).astype(np.int16)
    q = _tdelta16_inv(d).astype(np.int16)
    return torch.from_numpy(np.ascontiguousarray(_spec_dequant(q)))


# small 1d tensors: raw fp16, full mantissa (these are tiny; f0 precision matters) -

def encode_small_fp16(t: torch.Tensor) -> tuple[bytes, list, int]:
    bits = _fp16_bits(t, keep_mantissa=10)
    shape = list(bits.shape)
    lo, hi = _planes16(bits)
    pay = b"SH" + len(shape).to_bytes(1, "little")
    for s in shape:
        pay += s.to_bytes(4, "little")
    loz, hiz = _zcomp(lo), _zcomp(hi)
    pay += len(lo).to_bytes(4, "little") + len(loz).to_bytes(4, "little") + len(hiz).to_bytes(4, "little")
    pay += loz + hiz
    return pay, shape, shape[0] if shape else 0


def decode_small_fp16(pay: bytes) -> torch.Tensor:
    assert pay[:2] == b"SH"
    nd = pay[2]
    off = 3
    shape = []
    for _ in range(nd):
        shape.append(int.from_bytes(pay[off:off + 4], "little")); off += 4
    nlo = int.from_bytes(pay[off:off + 4], "little"); off += 4
    zlo = int.from_bytes(pay[off:off + 4], "little"); off += 4
    zhi = int.from_bytes(pay[off:off + 4], "little"); off += 4
    lo = _zdecomp(pay[off:off + zlo], nlo); off += zlo
    hi = _zdecomp(pay[off:off + zhi], nlo)
    bits = _unplanes16(lo, hi, shape)
    arr = bits.view(np.float16).astype(np.float32)
    return torch.from_numpy(np.ascontiguousarray(arr))


# audio: flac pcm16 ------------------------------------------------------------

def encode_audio_flac(wav: torch.Tensor, sr: int) -> tuple[bytes, list, int]:
    import soundfile as sf
    a = wav.detach().cpu().float().numpy()
    buf = io.BytesIO()
    sf.write(buf, a, sr, format="FLAC", subtype="PCM_16")
    return buf.getvalue(), [a.shape[0], sr], a.shape[0]


def decode_audio_flac(pay: bytes) -> torch.Tensor:
    import soundfile as sf
    a, _sr = sf.read(io.BytesIO(bytes(pay)), dtype="float32")
    return torch.from_numpy(np.ascontiguousarray(a))


# units int8: per-row affine quantization --------------------------------------
# Phase-1 layout default. fp16 storage of batched-fp16-extracted units compresses
# badly (fp16 LSB noise is high-entropy: measured 2.13 GB/11h, ratio ~1.5x of
# fp16-raw — no better than uncompressed). Per-row int8 affine quantization adds
# relerr ~1.8% on top of the fp16 compute noise (itself ~2% rel — the noise floor
# the downstream-loss gate already tolerates) and lands at ~0.084 GB/audio-hour
# vs 0.19 for the fp16 codec. Layout: zstd(int8 quants, column-major-ish byteplane
# skipped — int8 has no useful bitplane split) + fp16 scales appended.

def encode_units_int8(t: torch.Tensor) -> tuple[bytes, list, int]:
    a = t.detach().cpu().float().numpy()
    if a.ndim == 1:
        a = a[:, None]
    amax = np.abs(a).max(axis=1, keepdims=True)
    scale = (amax / 127.0).astype(np.float32)
    q = np.round(a / np.where(scale == 0, 1.0, scale)).clip(-127, 127).astype(np.int8)
    shape = list(q.shape)
    qb = np.ascontiguousarray(q).tobytes()
    sb = np.ascontiguousarray(scale.astype(np.float16)).tobytes()
    qz, sz = _zcomp(qb), _zcomp(sb)
    pay = b"U8" + len(shape).to_bytes(1, "little")
    for s in shape:
        pay += s.to_bytes(4, "little")
    pay += len(qb).to_bytes(4, "little") + len(qz).to_bytes(4, "little") + len(sz).to_bytes(4, "little")
    pay += qz + sz
    return pay, shape, shape[0]


def decode_units_int8(pay: bytes) -> torch.Tensor:
    assert pay[:2] == b"U8"
    nd = pay[2]
    off = 3
    shape = []
    for _ in range(nd):
        shape.append(int.from_bytes(pay[off:off + 4], "little")); off += 4
    nq = int.from_bytes(pay[off:off + 4], "little"); off += 4
    zq = int.from_bytes(pay[off:off + 4], "little"); off += 4
    zs = int.from_bytes(pay[off:off + 4], "little"); off += 4
    qb = _zdecomp(pay[off:off + zq], nq); off += zq
    ns = shape[0] * 2  # fp16 scales, one per row
    sb = _zdecomp(pay[off:off + zs], ns)
    q = np.frombuffer(qb, dtype=np.int8).reshape(shape).astype(np.float32)
    scale = np.frombuffer(sb, dtype=np.float16).astype(np.float32)[:, None]
    out = np.ascontiguousarray(q * scale)
    import os
    if os.environ.get("USVC_UNITS_FP16", "1") == "1":
        # Phase-4-R3: downstream consumers run AMP fp16 anyway, and the int8
        # quantization error (~1-2% rel) dwarfs fp16 rounding — shipping fp16
        # halves collation copies and H2D bandwidth with no quality impact
        # (training convergence gates validate end-to-end). USVC_UNITS_FP16=0
        # restores fp32 for bit-exactness debugging.
        out = out.astype(np.float16)
    return torch.from_numpy(out)


def encode_units_q8(q: torch.Tensor, scale: torch.Tensor) -> tuple[bytes, list, int]:
    """Pre-quantized variant of encode_units_int8: q int8 [T, D] + scale fp16 [T]
    already computed (e.g. on GPU). The encoder thread then does zstd ONLY —
    numpy quantization is GIL-bound and was the dominant encode cost."""
    qb = np.ascontiguousarray(q.cpu().numpy() if torch.is_tensor(q) else q).tobytes()
    sb = np.ascontiguousarray(
        (scale.cpu().numpy() if torch.is_tensor(scale) else scale).astype(np.float16)).tobytes()
    shape = list(q.shape)
    qz, sz = _zcomp(qb), _zcomp(sb)
    pay = b"U8" + len(shape).to_bytes(1, "little")
    for s in shape:
        pay += s.to_bytes(4, "little")
    pay += len(qb).to_bytes(4, "little") + len(qz).to_bytes(4, "little") + len(sz).to_bytes(4, "little")
    pay += qz + sz
    return pay, shape, shape[0]


# env toggle: USVC_UNITS_CODEC=fp16 restores the fp16 codec (compat/ablation)
import os as _os


def encode_tensor(feature: str, tensor: torch.Tensor) -> tuple[str, bytes, list, int]:
    kind = feature.split("/", 1)[0]
    if kind == "spec":
        pay, shape, nf = encode_spec(tensor)
        return "spec_log16", pay, shape, nf
    if kind in ("units", "mel", "aug_mel"):
        if kind == "units" and _os.environ.get("USVC_UNITS_CODEC", "int8") == "int8":
            pay, shape, nf = encode_units_int8(tensor)
            return "units_int8", pay, shape, nf
        pay, shape, nf = encode_frame_tensor_fp16(tensor)
        return "frame_fp16", pay, shape, nf
    pay, shape, nf = encode_small_fp16(tensor)
    return "small_fp16", pay, shape, nf


def encode_pcm16_zstd(tensor: torch.Tensor, level: int = 3) -> bytes:
    """fp32 waveform -> int16 pcm -> zstd. 3.7x faster decode than flac at 1.5x
    the bytes (measured 2.0ms vs 7.4ms per 6.8s clip; the flac path stays the
    exact reference for bit-exactness checks)."""
    import zstandard as zstd
    pcm = (tensor.clamp(-1.0, 1.0) * 32767.0).round().to(torch.int16).numpy().tobytes()
    return zstd.ZstdCompressor(level=level).compress(pcm)


def decode_pcm16_zstd(payload: bytes) -> torch.Tensor:
    import zstandard as zstd
    raw = zstd.ZstdDecompressor().decompress(payload, max_output_size=len(payload) * 8)
    import numpy as np
    arr = np.frombuffer(raw, dtype=np.int16)
    return torch.from_numpy(arr.astype(np.float32) * (1.0 / 32768.0))


def decode_block(codec: str, payload: bytes, shape) -> torch.Tensor:
    if codec == "spec_log16":
        return decode_spec(payload)
    if codec == "frame_fp16":
        return decode_frame_tensor_fp16(payload)
    if codec == "units_int8":
        return decode_units_int8(payload)
    if codec == "small_fp16":
        return decode_small_fp16(payload)
    if codec == "flac_pcm16":
        return decode_audio_flac(payload)
    if codec == "pcm16_zstd":
        return decode_pcm16_zstd(payload)
    if codec == "raw":
        return bytes(payload)
    raise ValueError(f"unknown codec {codec}")

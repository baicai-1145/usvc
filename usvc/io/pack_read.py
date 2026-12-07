"""Pack-aware feature loading for training datasets. Transparent fallback:
if <dataset>/pack.idx exists and has the requested feature tag, read from the
container; else use the legacy scattered .pt files. Datasets keep their exact
item semantics — this module only swaps the byte source.
"""
from __future__ import annotations

import threading
from pathlib import Path

import torch

_FLAC_TAG = "audio44k/flac"
_PCM_TAG = "audio44k/pcm16"

_cache_lock = threading.Lock()
_readers: dict = {}


def get_reader(dataset_dir):
    key = str(dataset_dir)
    with _cache_lock:
        r = _readers.get(key)
        if r is None:
            from .pack import PackReader
            r = PackReader(dataset_dir, cache_entries=512)
            _readers[key] = r
        return r


def packed_available(dataset_dir) -> bool:
    return (Path(dataset_dir) / "pack.idx").is_file()


def feature_tag(kind, encoder_kind, fhash):
    return f"units/{encoder_kind}/{fhash}" if kind == "units" else f"{kind}/{fhash}"


def load_feature(dataset_dir, kind, fhash, encoder_kind, speaker, stem, legacy_path):
    """fp32 CPU tensor from the pack when present, else legacy torch.load."""
    if packed_available(dataset_dir):
        r = get_reader(dataset_dir)
        tag = feature_tag(kind, encoder_kind, fhash)
        if r.exists(tag, speaker, stem):
            return r.read(tag, speaker, stem)
    return torch.load(legacy_path, weights_only=True, map_location="cpu")


def load_wav(dataset_dir, speaker, stem, legacy_path):
    """fp32 1d tensor: packed flac decode, else soundfile on the staged wav,
    else (dangling symlink to a deleted staging dir) the original source tree."""
    if packed_available(dataset_dir):
        r = get_reader(dataset_dir)
        # Phase-4-R2: zstd-pcm16 audio blocks decode 3.7x faster than flac
        # (2.0ms vs 7.4ms per clip); prefer them when both are present.
        if r.exists(_PCM_TAG, speaker, stem):
            return r.read(_PCM_TAG, speaker, stem)
        if r.exists(_FLAC_TAG, speaker, stem):
            return r.read(_FLAC_TAG, speaker, stem)
    import soundfile as sf
    legacy_path = Path(legacy_path)
    try:
        return torch.from_numpy(sf.read(str(legacy_path), dtype="float32")[0])
    except Exception:
        # dangling symlink (staging cleaned up): resolve through the source corpus
        import os
        if legacy_path.is_symlink() and not legacy_path.exists():
            target = os.readlink(legacy_path)
            # staged path .../data/<ds>/audio/<spk>/<stem>.wav — fall back to the
            # original M4Singer flac with the same stem when present
            cand = Path(dataset_dir).parent / "M4Singer" / "flac" / (stem + ".flac")
            if cand.is_file():
                return torch.from_numpy(sf.read(str(cand), dtype="float32")[0])
            raise FileNotFoundError(f"wav unreadable at {legacy_path} (target {target}) and no fallback source") from None
        raise

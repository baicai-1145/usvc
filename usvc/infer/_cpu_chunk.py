"""CPU chunk-parallel NSF-HiFiGAN inference (Phase CPU-v3 R3).

Leader-designed split, validated here: the sine source (SineGen / m_source) carries the
CUMULATIVE phase across the whole utterance and is cheap (<2% of vocoder time), so it runs
ONCE on the full f0. The heavy stack (conv_pre -> ups -> resblocks -> conv_post) has only a
finite receptive field, so splitting it into chunks that share ``overlap`` mel frames of
context and cropping the overlap afterwards reproduces the full-run output. Earlier
chunking failed (mel L2 9.43%) precisely because it re-ran the sine phase per chunk.

``noise_sigma`` must be 0 (the shipped NSF-HiFiGAN config is) — otherwise the per-chunk
randn draws break determinism; the driver asserts this.
"""
from __future__ import annotations

import numpy as np
import torch

_WORKER: dict = {}


def chunk_bounds(T: int, nchunks: int, overlap: int):
    """Equal-length mel-frame chunks with ``overlap`` shared frames on each side."""
    step = max(1, T // nchunks)
    out = []
    for i in range(nchunks):
        s = i * step
        e = T if i == nchunks - 1 else (i + 1) * step
        out.append((s, e, max(0, s - overlap), min(T, e + overlap)))
    return out


def _init_worker(vocoder_dir: str, nthreads: int, device: str):
    torch.set_num_threads(max(1, int(nthreads)))
    from pathlib import Path

    from usvc.nn.vocoder.nsf_hifigan import NSFHiFiGAN
    vdir = Path(vocoder_dir)
    voc = NSFHiFiGAN(vdir / "config.json", vdir / "model.ckpt", device=device, is_half=False)
    voc.generator._use_cl = True
    _WORKER["voc"] = voc


def _run_chunk(job):
    """Child: run the conv stack for one mel chunk; sine source arrives precomputed."""
    voc = _WORKER["voc"]
    gen = voc.generator
    mel_np, src_np, crop_lo, crop_hi = job
    mel = torch.from_numpy(mel_np)                     # [1, Tchunk, M]
    src = torch.from_numpy(src_np)                     # [1, 1, Tchunk*upp]
    with torch.inference_mode():
        wav = gen(mel.transpose(1, 2), None, har_source=src)
    # forward_cl returns [B, 1, L] (it already squeezes the (1,T) channels_last dim);
    # older/eager variants may hand back [B, 1, 1, L] — normalise both.
    while wav.dim() > 3:
        wav = wav.squeeze(2)
    return np.ascontiguousarray(wav[0, 0].numpy()[crop_lo:crop_hi])


def parallel_vocoder(mel: torch.Tensor, f0: torch.Tensor, *, vocoder_dir: str,
                     nchunks: int, threads: int, overlap: int = 16,
                     device: str = "cpu", gen=None) -> torch.Tensor:
    """mel [1,T,128] + f0 [1,T] -> wav [1,1,T*hop] using ``nchunks`` procs × ``threads``.

    Sine source computed once on the full f0 (parent or shared), then conv chunks run in
    parallel worker processes with ``overlap`` frames of shared context.
    """
    import multiprocessing as mp
    from pathlib import Path

    import json
    with open(Path(vocoder_dir) / "config.json") as f:
        cfg = json.load(f)
    assert float(cfg.get("noise_sigma") or 0.0) == 0.0, "chunking requires noise_sigma=0"
    hop = int(cfg["hop_size"])
    upp = int(np.prod(cfg["upsample_rates"][:2])) if cfg.get("mini_nsf") else int(np.prod(cfg["upsample_rates"]))

    # sine source ONCE, on the full f0 (cheap + cumulative phase stays continuous)
    if gen is None:
        from usvc.nn.vocoder.nsf_hifigan import NSFHiFiGAN
        voc = NSFHiFiGAN(Path(vocoder_dir) / "config.json", Path(vocoder_dir) / "model.ckpt",
                         device=device, is_half=False)
        gen = voc.generator
    gen._use_cl = True
    with torch.inference_mode():
        src_full = gen.har_source(f0.squeeze(1) if f0.dim() == 3 else f0)  # [1,1,T*upp]
    src_np = src_full.numpy()
    mel_np = mel.numpy()
    T = mel.shape[1]

    jobs = []
    for (s, e, s_ext, e_ext) in chunk_bounds(T, nchunks, overlap):
        jobs.append((np.ascontiguousarray(mel_np[:, s_ext:e_ext, :]),
                     np.ascontiguousarray(src_np[:, :, s_ext * upp:e_ext * upp]),
                     (s - s_ext) * hop, (e - s_ext) * hop))
    # Persistent pool: building the vocoder + spawn bootstrap costs ~1-2 s per worker, which
    # would dominate a single short conversion. Pool is keyed by topology and reused.
    # spawn (not fork): forking after torch's OpenMP pool is initialized can deadlock.
    pool = _get_pool(str(vocoder_dir), threads, nchunks, device)
    parts = pool.map(_run_chunk, jobs)
    out = np.concatenate(parts, axis=-1)
    return torch.from_numpy(out)[None, None, :]


_POOLS: dict = {}
CPU_CHUNK_MIN_FRAMES = 600  # ~7 s of 44.1k/512 audio; below this, spawn cost dominates


def _get_pool(vocoder_dir: str, threads: int, nchunks: int, device: str):
    import multiprocessing as mp
    key = (vocoder_dir, int(threads), int(nchunks), device)
    hit = _POOLS.get(key)
    if hit is not None:
        return hit
    # spawn, NOT fork: forking after torch's OpenMP/oneDNN thread pool is initialised
    # deadlocks the workers (reproduced: all workers at 0% CPU forever). Spawn costs a
    # one-time ~5-10 s per process (torch re-import), so chunk-parallel is only enabled
    # above CPU_CHUNK_MIN_FRAMES where the saving outweighs it, and the pool is persistent.
    ctx = mp.get_context("spawn")
    pool = ctx.Pool(int(nchunks), initializer=_init_worker,
                    initargs=(vocoder_dir, int(threads), device))
    _POOLS[key] = pool
    return pool


def shutdown_pools():
    for p in list(_POOLS.values()):
        try:
            p.terminate()
            p.join(timeout=2)
        except Exception:
            pass
    _POOLS.clear()

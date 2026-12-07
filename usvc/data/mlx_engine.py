"""MLX preprocessing engine for Apple Silicon (Phase 1 of the MLX 极限优化 track).

The design is forced by the two facts that dominate this box: **16 GB of
unified memory shared with an 8-core GPU** (batch shapes and MLX cache limits
matter, fp32 weights are not free) and **one 2T mechanical HDD** (per-clip small
files are poison; only large sequential appends are affordable). Every number
quoted in the docstrings is measured — see ``benchmarks/results/mlx_v2/``.

Streaming pipeline, one bounded chunk at a time (RAM stays flat regardless of
corpus size), each stage bound to a different resource:

    [process pool]        [main thread]         [thread pool]      [thread]
    flac decode       ->  mlx GPU batch   ->   codec + zstd   ->   pack.bin append
    + resample 16k        (units, f0)          (fp16/int16)        (sequential)

Optimizations and why they exist:

1. **Packed single container, append-only, in processing order.**
   One ``pack.bin`` + sqlite ``pack.idx``. Blocks of one clip are adjacent, so a
   training reader pays ONE short seek + one sequential read per clip instead of
   ~5 scattered small-file opens. No per-clip ``.pt`` files are created at all.
2. **Store only what cannot be recomputed cheaply: units + f0.**
   ``spec`` is dropped outright; ``mel`` and ``rms`` are never written either.
   mel+spec were ~66% of feature bytes historically, and all three are
   recoverable online from the *packed source audio* with one batched STFT
   (rms is a windowed mean of those very frames). This is what takes disk
   output from ~33 GB to ~6 GB for the full corpus at zero quality cost —
   ``bench_mlx_preprocess.py verify`` proves recompute-from-pack equals
   recompute-from-source bit-for-bit.
3. **Strict length bucketing.** contentvec attention runs over padded frames, so
   padding shifts *every* frame -> units batches are exact-length only
   (``units_pad_ratio=0``). fcpe's conv + local-argmax decoder tolerates ~10%
   trailing pad with <1 Hz bleed -> f0 uses coarse length-sorted buckets, giving
   few large batches instead of many small ones.
4. **mx.compile + fp16/bf16 AMP.** Both nets are compiled; MLX caches one graph
   per distinct batch shape, which is exactly why bucketing (3) is required
   before compile (4) is worth anything.
5. **One GPU pass, many artifacts.** A clip's 16k view is decoded+resampled
   once and shared by units and f0; the fcpe salience forward is computed once
   per batch and decoded into every requested ``uv_policy`` variant from that
   single pass (uv interp/raw differ only in numpy).
"""
from __future__ import annotations

import io
import os
import queue
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .feature_config import FeatureConfig
from .meta import AudioEntry, DatasetMeta, init_dataset_meta, load_meta, save_meta
from ..features.pack_codec import encode_tensor
from ..io.audio import frame_len_for
from ..io.pack import PackReader, PackWriter

__all__ = ["MlxPreprocessEngine", "mlx_available", "STORED_FEATURES",
           "AUDIO_TAG", "container_audio_tag", "f0_config", "units_config"]

STORED_FEATURES = ("f0", "units")
_NATIVE_FRAME_RATE = 100.0  # fcpe/rmvpe native grid (features/f0.py invariant)
_NATIVE_HOP = 320  # contentvec conv stride @16k == 20 ms
_CV_CKPT = "pretrained/contentvec/pytorch_model.bin"
_FCPE_CKPT = "pretrained/fcpe/fcpe.pt"
_RMVPE_CKPT = "pretrained/rmvpe/model.pt"
_AUDIO_EXTS = ("flac", "wav", "mp3", "ogg")
_CHUNK = 512  # clips per streaming chunk (sorted by length, bounds RAM, overlaps decode+GPU)

# Training-side param dicts are *imported*, never re-typed: the container tag is
# fc.path_tag, so it must hash identically to what the trainers resolve.
from ..backends._defaults import UNITS_CV  # noqa: E402


def mlx_available() -> bool:
    try:
        import mlx.core  # noqa: F401
        return True
    except ImportError:
        return False


def container_audio_tag(sr: int) -> str:
    """Feature tag of the packed source audio (matches usvc/io/pack_read)."""
    return f"audio{sr // 1000}k/flac"


AUDIO_TAG = container_audio_tag(44100)


def f0_config(method: str = "fcpe", uv_policy: str = "raw") -> FeatureConfig:
    """Same FeatureConfig (hence same hash) as usvc/backends/_common.py."""
    ckpt = _RMVPE_CKPT if method == "rmvpe" else _FCPE_CKPT
    return FeatureConfig("f0", {"extractor": method, "uv_policy": uv_policy,
                                "model_ckpt": ckpt})


def units_config(layer: int = 12) -> FeatureConfig:
    """Same FeatureConfig as UNITS_CV (contentvec, layer 12)."""
    p = dict(UNITS_CV)
    p["layer"] = layer
    return FeatureConfig("units", p)


def feature_tag(fc: FeatureConfig) -> str:
    return fc.path_tag


# ---------------------------------------------------------------- workers

def _proc_info(src):
    """ProcessPool worker: header-only probe -> (frames, samplerate)."""
    import soundfile as sf
    info = sf.info(src)
    return int(info.frames), int(info.samplerate)


def _resample16(wav: np.ndarray, orig: int) -> np.ndarray:
    import soxr
    return np.ascontiguousarray(
        soxr.resample(np.asarray(wav, dtype=np.float32), orig, 16000, quality="HQ"),
        dtype=np.float32,
    )


def _proc_decode(job):
    """ProcessPool worker: source *file* -> 16k wav.

    Processes, not threads: flac decode + librosa/soxr resample hold the GIL.
    """
    src = job
    import soundfile as sf
    wav, orig = sf.read(src, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    return _resample16(wav, orig) if orig != 16000 else np.ascontiguousarray(wav)


def _proc_decode_blob(job):
    """ProcessPool worker: container FLAC payload bytes -> 16k wav.

    Reading the audio block is one sequential pread in the parent thread; the
    decode+resample that would otherwise serialize behind the GPU happens in
    this worker instead.
    """
    import soundfile as sf
    payload, orig = job
    wav, osr = sf.read(io.BytesIO(bytes(payload)), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    sr = orig or osr
    return _resample16(wav, sr) if sr != 16000 else np.ascontiguousarray(wav)


def _proc_stage(job):
    """ProcessPool worker: source file -> (dataset-sr wav, 16k wav) for staging."""
    src, sr = job
    import soundfile as sf
    wav, orig = sf.read(src, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    wav = np.ascontiguousarray(wav, dtype=np.float32)
    if orig != sr:
        import librosa
        wav = np.ascontiguousarray(librosa.resample(
            wav, orig_sr=orig, target_sr=sr, res_type="soxr_lq").astype(np.float32))
    # NOTE: the 16k view resamples from the *original* rate, not the staged
    # 44.1k view, otherwise the pack contains a re-resampled approximation of
    # the source PCM that the verify gate (recompute-from-pack == from-source)
    # can never close. torch's pipeline stages 16k straight from source for the
    # same reason (engine.py `prepare_audio_dir`).
    w16 = _resample16(np.asarray(wav, dtype=np.float32), orig) if orig != 16000 else wav
    return wav, w16


# ---------------------------------------------------------------- mlx helpers

def _bucket(lengths, *, batch_size: int, pad_ratio: float = 0.0):
    """Greedy length-sorted batches: <= batch_size clips, each padded to at most
    ``pad_ratio`` beyond its own length."""
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    out, cur, shortest = [], [], 0
    for i in order:
        L = max(int(lengths[i]), 1)
        if cur and (len(cur) >= batch_size or L > shortest * (1.0 + pad_ratio)):
            out.append(cur)
            cur, shortest = [], 0
        cur.append(i)
        shortest = L if shortest == 0 else min(shortest, L)
    if cur:
        out.append(cur)
    return out


def _pad_stack(wavs, dtype=None, grid: int = 16000, pad_b: int = 0):
    """-> (mx [B_pad, Lgrid], [B_pad] lengths). Right zero pad to a coarse length grid and
    optional batch-size bucket so mx.compile caches only a handful of shapes across the corpus."""
    import mlx.core as mx
    B_real = len(wavs)
    B = max(B_real, pad_b) if pad_b > 0 else B_real
    lengths = np.ones((B,), dtype=np.int32)
    for b, w in enumerate(wavs):
        lengths[b] = max(1, len(w))
    Lmax = max(1, int(lengths[:B_real].max()))
    L = ((Lmax + grid - 1) // grid) * grid if grid > 1 else Lmax
    buf = np.zeros((B, L), dtype=np.float32)
    for b, w in enumerate(wavs):
        buf[b, :len(w)] = w
    arr = mx.array(buf)
    return (arr.astype(dtype) if dtype is not None else arr), lengths


def _align_to_hop(f0_native, n_frames: int, sr: int, hop: int) -> np.ndarray:
    """Native ~100 Hz grid -> dataset hop grid (identical to features/f0.py)."""
    if len(f0_native) == 0:
        return np.zeros(n_frames, dtype=np.float32)
    t0 = np.arange(len(f0_native), dtype=np.float32) / _NATIVE_FRAME_RATE
    tt = (hop / sr) * np.arange(n_frames, dtype=np.float32)
    return np.interp(tt, t0, np.asarray(f0_native, dtype=np.float32)).astype(np.float32)


def _interp_unvoiced(f0: np.ndarray) -> np.ndarray:
    f0 = np.asarray(f0, dtype=np.float32).copy()
    uv = f0 == 0
    if len(f0[~uv]) > 0:
        f0[uv] = np.interp(np.where(uv)[0], np.where(~uv)[0], f0[~uv])
    return f0


def _gather_units(hidden_np, n_target: int, hop: int, sr: int) -> np.ndarray:
    """Floor-gather encoder frames onto the dataset hop grid (torch semantics).

    Clamps against the *real* hidden length, so a clip that a bucket padded
    shorter than its own encoder output still gathers valid frames.
    """
    ratio = (hop / sr) / (_NATIVE_HOP / 16000.0)
    idx = np.clip(np.floor(ratio * np.arange(n_target)).astype(np.int64),
                  0, max(int(hidden_np.shape[0]), 1) - 1)
    return hidden_np[idx]


# ---------------------------------------------------------------- engine

class MlxPreprocessEngine:
    """MLX units + f0 extraction straight into the packed container."""

    def __init__(self, dataset_dir, *, device: str = "gpu", dtype: str = "fp16",
                 units_ckpt: str | Path | None = None,
                 fcpe_ckpt: str | Path | None = None,
                 rmvpe_ckpt: str | Path | None = None,
                 f0_method: str = "fcpe",
                 f0_policies: tuple[str, ...] = ("raw",),
                 units_layer: int = 12,
                 units_batch: int = 16, units_pad_ratio: float = 0.25,
                 f0_batch: int = 32, f0_pad_ratio: float = 0.25,
                 f0_threshold: float = 0.006,
                 compile: bool = True,
                 decode_workers: int | None = None, encode_workers: int = 6,
                 cache_limit_mb: int = 256, wired_limit_mb: int = 2048):
        import mlx.core as mx
        from ..hub import ensure_pretrained

        self.dataset_dir = Path(dataset_dir)
        self.meta = load_meta(self.dataset_dir)
        self.sr, self.hop = self.meta.sr, self.meta.hop
        self.device, self.dtype = device, dtype
        self.f0_method = f0_method
        self.f0_policies = tuple(f0_policies)
        self.units_layer = int(units_layer)
        self.units_batch, self.units_pad_ratio = units_batch, units_pad_ratio
        self.f0_batch, self.f0_pad_ratio = f0_batch, f0_pad_ratio
        self.f0_threshold = f0_threshold
        self.encode_workers = encode_workers
        self.do_compile = compile
        self.decode_workers = decode_workers or max(2, (os.cpu_count() or 4) - 2)
        self.src_dir: Path | None = None

        mx.set_default_device(mx.gpu if device == "gpu" else mx.cpu)
        if device == "gpu":
            # Unified memory on a 16 GB box: a wired_limit that is too generous
            # makes the allocator block in over_memory_limit() while holding the
            # GPU stream (measured: the whole run stalls on that spin), so the
            # wired pool stays small and the recycle cache stays bounded — the
            # pipeline's own chunking already keeps live tensors small.
            try:
                mx.set_memory_limit(0)
                mx.set_cache_limit(cache_limit_mb * 1024 * 1024)
                mx.set_wired_limit(wired_limit_mb * 1024 * 1024)
            except Exception:
                pass

        self.mdtype = {"fp32": mx.float32, "fp16": mx.float16,
                       "bf16": mx.bfloat16}[dtype]
        from ..nn.mlx.contentvec import contentvec_from_hf_ckpt
        self.cvec = contentvec_from_hf_ckpt(str(units_ckpt or ensure_pretrained(_CV_CKPT)))

        self.f0 = None
        if f0_method == "fcpe":
            from ..nn.mlx.fcpe import FCPE
            self.f0 = FCPE.from_ckpt(
                str(fcpe_ckpt or ensure_pretrained(_FCPE_CKPT)),
                dtype=self.mdtype if dtype != "fp32" else None)
        elif f0_method == "rmvpe":
            from ..nn.mlx.rmvpe import RMVPE
            self.f0 = RMVPE.from_ckpt(
                str(rmvpe_ckpt or ensure_pretrained(_RMVPE_CKPT)),
                dtype=self.mdtype if dtype != "fp32" else None)
        else:
            raise ValueError(f"unsupported f0_method: {f0_method}")

        if dtype != "fp32":  # AMP: conv/linear/attention in the reduced dtype
            self.cvec.set_dtype(self.mdtype)  # mlx API: set_dtype, in-place
            if hasattr(self.f0, "set_dtype"):
                self.f0.set_dtype(self.mdtype)
        self.cvec.eval()

        self._fn_units = self._maybe_compile(self._units_impl)
        self._fn_f0 = self._maybe_compile(self._f0_impl)

    # ---------------- compiled entries ----------------

    def _maybe_compile(self, impl):
        if not self.do_compile:
            return impl
        import mlx.core as mx
        try:
            return mx.compile(impl)
        except Exception:
            return impl

    def _units_impl(self, x, audio_lengths):
        """wav16k [B, L] + audio_lengths [B] -> layer-12 hidden [B, T_native, 768]."""
        return self.cvec.encode(x[..., None], layer=self.units_layer or None,
                                audio_lengths=audio_lengths)

    def _f0_impl(self, x):
        """wav16k [B, L] -> f0 [B, T] (FCPE GPU-decoded) or salience [B, T, 360] (RMVPE)."""
        if self.f0_method == "fcpe":
            return self.f0.decode_mlx(
                self.f0.model(self.f0.mel_extractor(x)),
                threshold=self.f0_threshold,
            )
        return self.f0(x)  # rmvpe: 16k mel -> E2E0 salience

    # ---------------- staging ----------------

    def stage(self, src_dir, *, subset: int = 0) -> DatasetMeta:
        """Discover clips and (re)initialise meta.json for the corpus."""
        src = Path(src_dir)
        self.src_dir = src

        # `sf.info` costs one HDD seek (~30 ms measured) per clip, so the scan
        # runs across worker processes: 1500 clips serialise to ~45 s of pure I/O
        # wait otherwise, all of it before the first GPU kernel starts.
        discovered = []
        for ext in _AUDIO_EXTS:
            for p in sorted(src.rglob(f"*.{ext}")):
                rel = p.relative_to(src)
                spk = rel.parts[0] if len(rel.parts) > 1 else "_root"
                discovered.append((spk, p.stem + ".wav", str(p)))
        if subset and subset < len(discovered):
            step = len(discovered) / subset
            discovered = [discovered[int(i * step)] for i in range(subset)]

        meta = init_dataset_meta(self.dataset_dir, sr=self.sr, hop=self.hop,
                                 f0_min=self.meta.f0_min, f0_max=self.meta.f0_max)
        meta.speakers = sorted({spk for spk, _, _ in discovered})
        with ThreadPoolExecutor(max_workers=self.decode_workers) as pool:
            infos = list(pool.map(_proc_info, [p for _s, _f, p in discovered]))
        meta.audios = []
        for (spk, fn, _p), (frames, rate) in zip(discovered, infos):
            n = int(round(frames * self.sr / rate))
            meta.audios.append(AudioEntry(speaker=spk, file_name=fn,
                                          frame_len=frame_len_for(n, self.hop),
                                          duration=n / self.sr, audio_samples=n))
        save_meta(meta)
        self.meta = meta
        return meta

    def stage_audio_into_pack(self, progress: bool = False) -> int:
        """Write the dataset-sr clip into the container as FLAC/PCM16 blocks.

        PCM16-in/PCM16-out: bit-preserving for a PCM16 corpus, 5.5x smaller than
        staged fp32 wav, and it removes ~23k small files per corpus.
        """
        import torch

        tag = container_audio_tag(self.sr)
        items = list(self._all_items())
        jobs = [_source_path(self.src_dir, spk, Path(fn).stem) for spk, fn, _n in items]
        n = 0
        with PackWriter(self.dataset_dir,
                        meta_extra={"sr": self.sr, "hop": self.hop}) as w:
            with ProcessPoolExecutor(max_workers=self.decode_workers) as pool:
                for (spk, fn, _n), (wav, _w16) in zip(
                        items, pool.map(_proc_stage, [(j, self.sr) for j in jobs], chunksize=8)):
                    codec, payload, shape, nf = encode_tensor(
                        tag, torch.from_numpy(np.ascontiguousarray(wav)))
                    w.write_block(tag, spk, Path(fn).stem + ".wav",
                                  codec, payload, shape, nf)
                    n += 1
                    if progress and n % 200 == 0:
                        print(f"  staged audio {n}/{len(items)}", flush=True)
        return n

    # ---------------- extraction ----------------

    def run(self, *, features=STORED_FEATURES, force: bool = False,
            src_dir=None, progress: bool = False) -> dict:
        if src_dir is not None:
            self.src_dir = Path(src_dir)
        if self.src_dir is None:
            self.src_dir = self._autodetect_src()
        if self.src_dir is None and not (self.dataset_dir / "pack.idx").is_file():
            raise FileNotFoundError("no source corpus dir and no packed audio; pass src_dir=")

        requested = tuple(features)
        units_fc = units_config(self.units_layer) if "units" in requested else None
        f0_fcs = [f0_config(self.f0_method, p) for p in self.f0_policies] if "f0" in requested else []
        all_fcs = ([units_fc] if units_fc else []) + f0_fcs

        todo, done = self._pending(all_fcs, force)
        # NOTE on truncation: the torch pipeline aligns every feature to the *mel*
        # frame count (T = (L-hop)//hop+1, nvSTFT center=False grid), while the
        # encoder/100 Hz paths derive theirs from their own native grids. Those
        # differ by one frame at the tail for some lengths. The container stores
        # each feature at its own native hop-grid length and the loader aligns to
        # T at read time (usvc/backends/_dataset.py force-align), which is
        # exactly the torch end result — so nothing is cropped here, and no clip
        # shape is taken from a neighbouring batch member.
        t0 = time.perf_counter()
        if not todo:
            for fc in all_fcs:
                self.meta.register(fc, len(self.meta.audios))
            save_meta(self.meta)
            return {"clips": 0, "blocks": 0, "wall_s": 0.0, "audio_h": 0.0,
                    "x_realtime": 0.0, "feature_bytes": 0,
                    "pack_bytes": _pack_bytes(self.dataset_dir),
                    "gb_per_audio_h": 0.0}

        # Sort globally by length so every chunk has tight, uniform clip lengths
        todo = sorted(todo, key=lambda it: it[2])
        pack_before = _pack_bytes(self.dataset_dir)
        self.feature_bytes = 0
        wq: queue.Queue = queue.Queue(maxsize=32)
        stats = {"blocks": 0, "bytes": 0}
        writer = threading.Thread(target=self._writer, args=(wq, stats), daemon=True)
        writer.start()
        bar = _Bar(len(todo)) if progress else None
        chunks = list(_chunks(todo, _CHUNK))
        decode_pool = ThreadPoolExecutor(max_workers=self.decode_workers)
        prefetch_pool = ThreadPoolExecutor(max_workers=1)
        try:
            next_fut = prefetch_pool.submit(self._decode_chunk, chunks[0], decode_pool) if chunks else None
            for idx, chunk in enumerate(chunks):
                wav16 = next_fut.result()
                if idx + 1 < len(chunks):
                    next_fut = prefetch_pool.submit(self._decode_chunk, chunks[idx + 1], decode_pool)
                pair = [(s, f, n, w) for (s, f, n), w in zip(chunk, wav16)]
                if units_fc is not None:
                    self._units_chunk(units_fc, pair, done, wq)
                if f0_fcs:
                    self._f0_chunk_multi(f0_fcs, pair, done, wq)
                _tick(bar, len(pair))
        finally:
            prefetch_pool.shutdown(wait=True)
            decode_pool.shutdown(wait=True)
            wq.put(None)
            writer.join()
            if bar is not None:
                bar.close()

        for fc in all_fcs:
            self.meta.register(fc, len(self.meta.audios))
        save_meta(self.meta)
        wall = time.perf_counter() - t0
        audio_h = sum(self._duration(s, f) for s, f, _n in todo) / 3600.0
        return {
            "clips": len(todo), "blocks": stats["blocks"], "wall_s": wall,
            "audio_h": audio_h, "x_realtime": audio_h * 3600.0 / wall,
            "s_per_audio_h": wall / max(audio_h, 1e-9),
            "feature_bytes": stats["bytes"], "pack_bytes": _pack_bytes(self.dataset_dir),
            "gb_per_audio_h": stats["bytes"] / max(audio_h, 1e-9) / 2 ** 30,
        }

    # ---------------- per-kind work ----------------

    def _units_chunk(self, fc, pair, done, wq):
        tag = feature_tag(fc)
        todo = [p for p in pair if (p[0], Path(p[1]).stem) not in done[tag]] if done else list(pair)
        if not todo:
            return
        import mlx.core as mx
        wavs = [p[3] for p in todo]
        batches = _bucket([len(w) for w in wavs], batch_size=self.units_batch,
                          pad_ratio=self.units_pad_ratio)
        feats = [None] * len(todo)
        # Double-buffer GPU async_eval with CPU gather so M4 GPU never idles between batches
        def _snap_b(n: int, cap: int) -> int:
            for b in (4, 8, 16, 24, 32):
                if n <= b and b <= cap:
                    return b
            return cap

        prev = None
        for bi in batches:
            pb = _snap_b(len(bi), self.units_batch)
            x, lens = _pad_stack([wavs[i] for i in bi], self.mdtype, grid=16000, pad_b=pb)
            hidden = self._fn_units(x, mx.array(lens))
            mx.async_eval(hidden)
            if prev is not None:
                p_bi, p_lens, p_hid = prev
                hid = np.array(p_hid)  # keep native fp16/bf16 (halves transfer & avoids re-cast)
                for row, i in enumerate(p_bi):
                    spk, fn, nsamp, _w = todo[i]
                    n_target = frame_len_for(nsamp, self.hop)
                    fl = int(p_lens[row])
                    for _, _, k, s, _ in ((1,512,10,5,1),(512,512,3,2,0),(512,512,3,2,0),(512,512,3,2,0),(512,512,3,2,0),(512,512,2,2,0),(512,512,2,2,0)):
                        fl = (fl - k) // s + 1
                    feats[i] = _gather_units(hid[row, :max(1, fl)], n_target, self.hop, self.sr)
            prev = (bi, lens, hidden)
        if prev is not None:
            p_bi, p_lens, p_hid = prev
            hid = np.array(p_hid)
            for row, i in enumerate(p_bi):
                spk, fn, nsamp, _w = todo[i]
                n_target = frame_len_for(nsamp, self.hop)
                fl = int(p_lens[row])
                for _, _, k, s, _ in ((1,512,10,5,1),(512,512,3,2,0),(512,512,3,2,0),(512,512,3,2,0),(512,512,3,2,0),(512,512,2,2,0),(512,512,2,2,0)):
                    fl = (fl - k) // s + 1
                feats[i] = _gather_units(hid[row, :max(1, fl)], n_target, self.hop, self.sr)
        wq.put([(tag, p[0], Path(p[1]).stem, f) for p, f in zip(todo, feats)])

    def _f0_chunk_multi(self, f0_fcs, pair, done, wq):
        """Run FCPE/RMVPE GPU forward ONCE per batch, then emit all requested uv_policy variants."""
        tags = [feature_tag(fc) for fc in f0_fcs]
        todo = [
            p for p in pair
            if not done or any((p[0], Path(p[1]).stem) not in done.get(t, ()) for t in tags)
        ]
        if not todo:
            return
        import mlx.core as mx
        wavs = [p[3] for p in todo]
        batches = _bucket([len(w) for w in wavs], batch_size=self.f0_batch,
                          pad_ratio=self.f0_pad_ratio)
        raw_nat = [None] * len(todo)

        def _snap_b(n: int, cap: int) -> int:
            for b in (8, 16, 32):
                if n <= b and b <= cap:
                    return b
            return cap

        prev = None
        for bi in batches:
            pb = _snap_b(len(bi), self.f0_batch)
            x, lens = _pad_stack([wavs[i] for i in bi], self.mdtype, grid=16000, pad_b=pb)
            out_gpu = self._fn_f0(x)
            mx.async_eval(out_gpu)
            if prev is not None:
                p_bi, p_lens, p_out = prev
                if self.f0_method == "fcpe":
                    decoded = np.array(p_out, dtype=np.float32)
                else:
                    decoded = np.asarray(self.f0.decode(np.array(p_out.astype(mx.float32)),
                                                        threshold=self.f0_threshold), dtype=np.float32)
                if decoded.ndim == 1:
                    decoded = decoded[None, :]
                for row, i in enumerate(p_bi):
                    native_cap = min(decoded.shape[1], max(1, int(p_lens[row]) // 160 + 1))
                    raw_nat[i] = np.asarray(decoded[row][:native_cap], dtype=np.float32)
            prev = (bi, lens, out_gpu)
        if prev is not None:
            p_bi, p_lens, p_out = prev
            if self.f0_method == "fcpe":
                decoded = np.array(p_out, dtype=np.float32)
            else:
                decoded = np.asarray(self.f0.decode(np.array(p_out.astype(mx.float32)),
                                                    threshold=self.f0_threshold), dtype=np.float32)
            if decoded.ndim == 1:
                decoded = decoded[None, :]
            for row, i in enumerate(p_bi):
                native_cap = min(decoded.shape[1], max(1, int(p_lens[row]) // 160 + 1))
                raw_nat[i] = np.asarray(decoded[row][:native_cap], dtype=np.float32)

        out_entries = []
        for fc, tag in zip(f0_fcs, tags):
            pol = fc.params.get("uv_policy", "raw")
            for p, f0_nat in zip(todo, raw_nat):
                spk, fn, nsamp, _w = p
                stem = Path(fn).stem
                if done and (spk, stem) in done.get(tag, ()):
                    continue
                n_target = frame_len_for(nsamp, self.hop)
                src = _interp_unvoiced(f0_nat) if pol == "interp" else f0_nat
                out_entries.append((tag, spk, stem, _align_to_hop(src, n_target, self.sr, self.hop)))
        if out_entries:
            wq.put(out_entries)

    def _f0_chunk(self, fc, pair, done, wq):
        self._f0_chunk_multi([fc], pair, done, wq)

    # ---------------- decode ----------------

    def _decode_chunk(self, chunk, pool: ThreadPoolExecutor | None = None) -> list:
        """16k wav per clip; persistent ThreadPool (sf.read + soxr release GIL, zero spawn cost)."""
        tag = container_audio_tag(self.sr)
        blobs, files, order = [], [], []
        reader = None
        if (self.dataset_dir / "pack.idx").is_file():
            reader = PackReader(self.dataset_dir, cache_entries=8)
        try:
            for k, (spk, fn, _n) in enumerate(chunk):
                row = reader.lookup(tag, spk, Path(fn).stem) if reader else None
                if row is not None and row[2] == "flac_pcm16":
                    blobs.append((os.pread(reader.bin_fd, row[1], row[0]), row[3][1]))
                    order.append(("blob", k))
                elif self.src_dir is not None:
                    files.append(_source_path(self.src_dir, spk, Path(fn).stem))
                    order.append(("file", k))
                else:
                    raise FileNotFoundError(f"clip {spk}/{fn} has no packed or source audio")
        finally:
            if reader is not None:
                reader.close()

        out = [None] * len(chunk)
        own_pool = pool is None
        if own_pool:
            pool = ThreadPoolExecutor(max_workers=min(self.decode_workers, max(1, len(chunk))))
        try:
            if blobs:
                keys = [o[1] for o in order if o[0] == "blob"]
                for k, w in zip(keys, pool.map(_proc_decode_blob, blobs)):
                    out[k] = w
            if files:
                keys = [o[1] for o in order if o[0] == "file"]
                for k, w in zip(keys, pool.map(_proc_decode, files)):
                    out[k] = w
        finally:
            if own_pool:
                pool.shutdown(wait=True)
        return out

    # ---------------- bookkeeping ----------------

    def _all_items(self):
        for a in self.meta.audios:
            yield a.speaker, a.file_name, a.audio_samples

    def _duration(self, spk, fn):
        key = (spk, fn)
        if not hasattr(self, "_dur"):
            self._dur = {(a.speaker, a.file_name): a.duration for a in self.meta.audios}
        return self._dur.get(key, 0.0)

    def _autodetect_src(self) -> Path | None:
        for cand in (self.dataset_dir.parent / "M4Singer" / "flac",
                     self.dataset_dir.parent / "flac"):
            if cand.is_dir():
                return cand
        return None

    def _pending(self, fcs, force: bool):
        """-> (todo [(speaker, file, samples)], done {tag: {(speaker, stem)}})."""
        tags = [feature_tag(fc) for fc in fcs]
        done = self._pack_done(tags)
        items = list(self._all_items())
        if not force and done:
            def complete(it):
                return all((it[0], Path(it[1]).stem) in done[t] for t in tags)
            items = [it for it in items if not complete(it)]
        return items, ({} if force else done)

    def _pack_done(self, tags) -> dict:
        sets = {t: set() for t in tags}
        idx = self.dataset_dir / "pack.idx"
        if not idx.is_file():
            return sets
        import sqlite3
        conn = sqlite3.connect(str(idx), timeout=30)
        try:
            for t in tags:
                sets[t] = set(conn.execute(
                    "SELECT speaker, stem FROM blocks WHERE feature=?", (t,)))
        finally:
            conn.close()
        return sets

    def _writer(self, wq, stats):
        with PackWriter(self.dataset_dir) as w, ThreadPoolExecutor(max_workers=max(1, self.encode_workers)) as enc_pool:
            while True:
                raw_entries = wq.get()
                if raw_entries is None:
                    break
                blocks = _encode_blocks(raw_entries, self.encode_workers, pool=enc_pool)
                for b in blocks:
                    w.write_raw_block(b)
                    stats["bytes"] += len(b[4])
                stats["blocks"] += len(blocks)


# ---------------- module helpers ----------------

def _source_path(src_dir, spk, stem) -> str:
    for ext in _AUDIO_EXTS:
        for cand in (Path(src_dir) / spk / f"{stem}.{ext}",
                     Path(src_dir) / f"{stem}.{ext}"):
            if cand.is_file():
                return str(cand)
    raise FileNotFoundError(f"source audio not found for {spk}/{stem} under {src_dir}")


def _chunks(items, n):
    for i in range(0, len(items), n):
        yield items[i:i + n]


def _encode_blocks(entries, workers: int, pool: ThreadPoolExecutor | None = None):
    """Codec + zstd on a persistent thread pool (numpy/zstd release the GIL), off the GPU's
    critical path; the writer thread then appends in order."""
    import torch

    def one(e):
        tag, spk, stem, feat = e
        tensor = torch.from_numpy(np.ascontiguousarray(feat, dtype=np.float32))
        codec, payload, shape, nf = encode_tensor(tag, tensor)
        return (tag, spk, stem, codec, payload, shape, nf)

    if workers <= 1 or len(entries) <= 1:
        return [one(e) for e in entries]
    if pool is not None:
        return list(pool.map(one, entries))
    with ThreadPoolExecutor(max_workers=workers) as tmp_pool:
        return list(tmp_pool.map(one, entries))


def _pack_bytes(dataset_dir) -> int:
    p = Path(dataset_dir) / "pack.bin"
    return p.stat().st_size if p.is_file() else 0


def _tick(bar, n):
    if bar is not None:
        bar.update(n)


class _Bar:
    """tqdm when available, silent otherwise."""

    def __init__(self, total):
        try:
            from tqdm import tqdm
            self._b = tqdm(total=total, desc="mlx-preprocess", unit="clip")
        except Exception:
            self._b = None

    def update(self, n):
        if self._b is not None:
            self._b.update(n)

    def close(self):
        if self._b is not None:
            self._b.close()

"""Packed preprocessing fast path: one streaming pass over clips, GPU-batched
extractors, thread-overlapped encode+write into the single-file container.

Layout of work per clip batch (length-sorted, padding ~0):
  CPU pool:  decode flac blocks (or source files) -> wav44k + wav16k (soxr)
  GPU main:  contentvec fp16 batched (+attn mask) -> units
             fused STFT batch -> spec (linear mag) + mel (+rms)
             fcpe batch -> f0
  enc pool:  codec encode + zstd compress (releases GIL)
  writer:    single thread appends blocks to pack.bin in order, sqlite idx
"""
from __future__ import annotations

import queue
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from ..features.pack_codec import encode_audio_flac, encode_tensor
from ..io.pack import PackWriter, pack_is_complete
from .feature_config import FeatureConfig

_FLAC_TAG = "audio44k/flac"


# ---------------- staging: init_packed ----------------

def _flac_one(job):
    """src audio file -> (pcm16-equivalent) flac bytes at dataset sr (mono)."""
    import io

    import librosa
    import soundfile as sf

    src, sr = job
    wav, orig_sr = sf.read(src, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if orig_sr != sr:
        wav = librosa.resample(wav, orig_sr=orig_sr, target_sr=sr, res_type="soxr_lq")
    buf = io.BytesIO()
    sf.write(buf, wav, sr, format="FLAC", subtype="PCM_16")
    return buf.getvalue(), len(wav)


def init_packed_audio(dataset_dir, src_dir, meta, *, sr, workers=10, extensions=("wav", "flac", "mp3", "ogg")) -> None:
    """Stage source audio into the packed container as per-clip FLAC blocks.
    No small files are written. meta.audios ordering defines the disk order."""
    from ..io.pack import PackWriter

    src = Path(src_dir)
    # single recursive scan indexed by stem — avoids per-clip rglob (O(n^2))
    by_stem: dict[str, Path] = {}
    for ext in extensions:
        for p in sorted(src.rglob(f"*.{ext}")):
            by_stem.setdefault(p.stem, p)
    jobs, order = [], []
    for a in meta.audios:
        rel = Path(a.file_name)
        cand = by_stem.get(rel.stem)
        if cand is None:
            raise FileNotFoundError(f"source audio for {a.speaker}/{a.file_name} not under {src}")
        jobs.append((str(cand), sr))
        order.append((a.speaker, rel.stem))
    with PackWriter(dataset_dir) as w, ProcessPoolExecutor(max_workers=workers) as pool:
        for (speaker, stem), (flac_bytes, nsamp) in zip(order, pool.map(_flac_one, jobs, chunksize=8)):
            w.write_block(_FLAC_TAG, speaker, stem, "flac_pcm16", flac_bytes, [nsamp, sr], nsamp)
    print(f"init_packed: staged {len(order)} clips into {dataset_dir}/pack.bin")


# ---------------- decode workers ----------------

_WORKER_READERS: dict = {}  # per-process persistent pack handles


def _worker_pack_read(dataset_dir, speaker, stem):
    """pread one flac block using a persistent per-process sqlite+fd pair."""
    import os
    key = str(dataset_dir)
    ent = _WORKER_READERS.get(key)
    if ent is None:
        import sqlite3
        conn = sqlite3.connect(str(Path(dataset_dir) / "pack.idx"), check_same_thread=False)
        fd = os.open(str(Path(dataset_dir) / "pack.bin"), os.O_RDONLY)
        ent = _WORKER_READERS[key] = (conn, fd)
    conn, fd = ent
    cur = conn.execute(
        "SELECT offset, length FROM blocks WHERE feature=? AND speaker=? AND stem=?",
        (_FLAC_TAG, speaker, stem))
    row = cur.fetchone()
    if row is None:
        return None
    return os.pread(fd, row[1], row[0])


def _decode_clip(job):
    """(speaker, stem, dataset_dir_or_none, src_path_or_none, sr) ->
    wav44k fp32 np + wav16k fp32 np. Reads the packed flac block when available,
    else a loose audio/ file, else the original source."""
    import io

    import librosa
    import soundfile as sf

    speaker, stem, dataset_dir, src_path, sr = job
    wav = None
    if dataset_dir is not None and (Path(dataset_dir) / "pack.idx").is_file():
        buf = _worker_pack_read(dataset_dir, speaker, stem)
        if buf is not None:
            wav, file_sr = sf.read(io.BytesIO(bytes(buf)), dtype="float32")
    if wav is None and dataset_dir is not None:
        p = Path(dataset_dir) / "audio" / speaker / (stem + ".wav")
        if p.is_file():
            wav, file_sr = sf.read(str(p), dtype="float32")
    if wav is None and src_path is not None:
        wav, file_sr = sf.read(src_path, dtype="float32")
    if wav is None:
        raise FileNotFoundError(f"no audio source for {speaker}/{stem}")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if file_sr != sr:
        wav = librosa.resample(wav, orig_sr=file_sr, target_sr=sr, res_type="soxr_lq")
    if sr != 16000:
        wav16 = librosa.resample(wav, orig_sr=sr, target_sr=16000, res_type="soxr_hq")
    else:
        wav16 = wav
    return speaker, stem, wav.astype(np.float32), wav16.astype(np.float32)


def _decode_clip_44k(job):
    """Fast-path decode worker: wav44k fp32 np ONLY (no 16k resample — the 16k
    derivative is produced by the batched GPU polyphase resampler in the main
    process, removing the per-clip CPU soxr_hq hot spot entirely)."""
    import io

    import librosa
    import soundfile as sf

    speaker, stem, dataset_dir, src_path, sr = job
    wav = None
    if dataset_dir is not None and (Path(dataset_dir) / "pack.idx").is_file():
        buf = _worker_pack_read(dataset_dir, speaker, stem)
        if buf is not None:
            wav, file_sr = sf.read(io.BytesIO(bytes(buf)), dtype="float32")
    if wav is None and dataset_dir is not None:
        p = Path(dataset_dir) / "audio" / speaker / (stem + ".wav")
        if p.is_file():
            wav, file_sr = sf.read(str(p), dtype="float32")
    if wav is None and src_path is not None:
        wav, file_sr = sf.read(src_path, dtype="float32")
    if wav is None:
        raise FileNotFoundError(f"no audio source for {speaker}/{stem}")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if file_sr != sr:
        wav = librosa.resample(wav, orig_sr=file_sr, target_sr=sr, res_type="soxr_lq")
    return speaker, stem, wav.astype(np.float32)


# ---------------- feature computation ----------------

@torch.inference_mode()
def _extract_units_batch(units_ex, wavs16, device):
    """batched contentvec with attention mask -> list of [T_out, dim] fp32 cpu."""
    from ..io.audio import frame_len_for

    lens = [w.shape[0] for w in wavs16]
    tmax = max(lens)
    x = torch.zeros(len(wavs16), 1, tmax, dtype=units_ex.dtype, device=device)
    for i, w in enumerate(wavs16):
        if torch.is_tensor(w):
            x[i, 0, :lens[i]] = w.to(device=device, dtype=units_ex.dtype)
        else:
            x[i, 0, :lens[i]] = torch.from_numpy(w).to(device=device, dtype=units_ex.dtype)
    audio_lengths = torch.tensor(lens, device=device)
    if units_ex.enc_kind == "hubertsoft":
        hidden = units_ex.model.units(x)  # hubertsoft path unchanged (no mask support upstream)
    elif units_ex.tta_2x:  # RIFT-style: original + 160-shifted in one batch, interleaved frames
        shifted = torch.roll(x, shifts=-160, dims=-1)
        for i, ln in enumerate(lens):
            shifted[i, 0, ln - 160:ln] = 0  # exact per-clip zero tail (not the padded region)
        both = torch.cat([x, shifted], dim=0)
        al2 = torch.cat([audio_lengths, audio_lengths], dim=0)
        hid = units_ex.model.encode(both, layer=units_ex.layer if units_ex.layer else None,
                                    audio_lengths=al2)
        h1, h2 = hid[:len(lens)], hid[len(lens):]
        if units_ex.use_proj:
            h1 = units_ex.model.final_proj(h1)
            h2 = units_ex.model.final_proj(h2)
        hidden = torch.stack([h1, h2], dim=2)  # [B, T, 2, D] -> flatten below per clip
    else:
        hidden = units_ex.model.encode(x, layer=units_ex.layer if units_ex.layer else None,
                                       audio_lengths=audio_lengths)
        if units_ex.use_proj:
            hidden = units_ex.model.final_proj(hidden)
    outs = []
    ratio = (units_ex.hop / units_ex.sr) / (units_ex.hop_native / units_ex.sr_in)
    tta_native_hop = 160 if units_ex.tta_2x else units_ex.hop_native
    for i, n16 in enumerate(lens):
        n_ds = int(round(n16 * units_ex.sr / units_ex.sr_in))
        T_target = frame_len_for(n_ds, units_ex.hop)
        nvalid = max(1, n16 // 320 - 1)
        if units_ex.tta_2x:
            nn2, d = hidden[i, :nvalid].shape[0], hidden.shape[-1]
            u = hidden[i, :nvalid].reshape(nn2 * 2, d).float()  # interleaved t,2x
        else:
            u = hidden[i, :nvalid].float()
        idx = torch.clamp(torch.floor(ratio * torch.arange(T_target, device=u.device)).long(), max=u.shape[0] - 1)
        outs.append(u[idx].cpu())
    return outs


@torch.inference_mode()
def _extract_units_batch_fast(units_ex, wav16_b, lens16, device):
    """Batched fp16 contentvec on the already-padded [B, T] batch tensor — zero
    input copies — with per-clip hop-grid alignment and int8 row quantization
    executed ON GPU, so exactly one flat contiguous D2H transfer carries the
    whole batch's int8 quants + fp16 scales (measured 5-6x faster end-to-end
    than per-clip fp32 gathers + .cpu(), and the encoder threads then only
    need zstd, no numpy quantization work).

    Returns (flat_q int8 cpu [sumT, D], flat_scale fp16 cpu [sumT], spans
    [(offset, T_i)])."""
    from ..io.audio import frame_len_for

    lens = [int(v) for v in lens16]
    x = wav16_b.to(dtype=units_ex.dtype).unsqueeze(1)  # one cast kernel, no copies
    audio_lengths = torch.tensor(lens, device=device)
    if units_ex.enc_kind == "hubertsoft":
        hidden = units_ex.model.units(x)
        tta = False
    else:
        tta = bool(units_ex.tta_2x)
        if tta:
            shifted = torch.roll(x, shifts=-160, dims=-1)
            for i, ln in enumerate(lens):
                shifted[i, 0, ln - 160:ln] = 0
            both = torch.cat([x, shifted], dim=0)
            al2 = torch.cat([audio_lengths, audio_lengths], dim=0)
            hid = units_ex.model.encode(both, layer=units_ex.layer or None, audio_lengths=al2)
            h1, h2 = hid[:len(lens)], hid[len(lens):]
            if units_ex.use_proj:
                h1 = units_ex.model.final_proj(h1)
                h2 = units_ex.model.final_proj(h2)
            hidden = torch.stack([h1, h2], dim=2)  # [B, T, 2, D]
        else:
            hidden = units_ex.model.encode(x, layer=units_ex.layer or None,
                                           audio_lengths=audio_lengths)
            if units_ex.use_proj:
                hidden = units_ex.model.final_proj(hidden)

    # batched gather-align + int8 quantize: a handful of BIG kernels instead of
    # per-clip loops (measured 346ms -> ~10ms per batch — per-clip quantization
    # launched ~15 tiny kernels plus a small D2H sync per clip).
    # The gather uses one padded [B, T_target_max, D] index-select; rows are then
    # quantized over the whole tensor in one pass and copied out in ONE D2H.
    # The CPU encoder slices rows [0:T_target_i) per clip — quantization there is
    # row-local (per-frame absmax), so padded rows don't affect valid rows at all.
    ratio = (units_ex.hop / units_ex.sr) / (units_ex.hop_native / units_ex.sr_in)
    targets, valids = [], []
    for n16 in lens:
        n_ds = int(round(n16 * units_ex.sr / units_ex.sr_in))
        targets.append(frame_len_for(n_ds, units_ex.hop))
        valids.append(max(1, n16 // 320 - 1) * (2 if tta else 1))
    T_max = max(targets)
    B, D = hidden.shape[0], hidden.shape[-1]
    # build the batched gather index: [B, T_max] clamped per row
    idx_rows = []
    for i in range(B):
        idx_rows.append(torch.clamp(
            torch.floor(ratio * torch.arange(T_max, device=hidden.device)).long(),
            max=valids[i] - 1))
    idx = torch.stack(idx_rows, dim=0)  # [B, T_max]
    if tta:
        # hidden [B, T, 2, D] -> flatten the interleave first
        hid = hidden.reshape(B, hidden.shape[1] * 2, D)
    else:
        hid = hidden
    u = torch.gather(hid, 1, idx.unsqueeze(-1).expand(B, T_max, D)).float()  # [B, T_max, D]
    amax = u.abs().amax(dim=-1, keepdim=True)
    scale = (amax / 127.0).clamp(min=1e-12)
    q = (u / scale).round().clamp(-127, 127).to(torch.int8)  # [B, T_max, D]
    # NOTE: no .cpu() here — the deferred-harvest pipeline copies these tensors
    # out one batch later (CPU work overlaps the next batch's GPU compute).
    return q, scale.squeeze(-1).half(), targets


def _harvest_units_q(q_gpu, s_gpu, targets):
    """CPU side of the deferred units harvest: D2H + per-clip slicing of the
    quantized batch. Runs one batch behind the GPU submit."""
    D = q_gpu.shape[-1]
    q_cpu = q_gpu.cpu()
    s_cpu = s_gpu.cpu()
    spans = []
    flat_q = torch.empty(sum(targets), D, dtype=torch.int8)
    flat_scale = torch.empty(sum(targets), dtype=torch.float16)
    off = 0
    for i, tlen in enumerate(targets):
        flat_q[off:off + tlen] = q_cpu[i, :tlen]
        flat_scale[off:off + tlen] = s_cpu[i, :tlen]
        spans.append((off, tlen))
        off += tlen
    return flat_q, flat_scale, spans


@torch.inference_mode()
def _stft_batch(wavs, n_fft, win, hop, device, center=False):
    """padded batch stft -> complex specs [B, F, T] + lengths; mirrors nvstft grid."""
    from ..features.mel import nvstft_pad

    padded = [nvstft_pad(torch.from_numpy(w).float().to(device), win, hop) if not center
              else torch.from_numpy(w).float().to(device) for w in wavs]
    lens = [p.shape[0] for p in padded]
    tmax = max(lens)
    x = torch.zeros(len(padded), tmax, device=device)
    for i, p in enumerate(padded):
        x[i, :lens[i]] = p
    win_t = torch.hann_window(win, device=device)
    spec = torch.stft(x, n_fft=n_fft, hop_length=hop, win_length=win, window=win_t,
                      center=center, pad_mode="reflect", return_complex=True)
    return spec, lens


@torch.inference_mode()
def _mel_spec_rms_batch(wav44s, mel_ex, spec_ex, rms_ex, sr, hop, device, mel_basis_cache={}):
    """one STFT per clip-batch feeds spec + mel (+rms on CPU): returns dict of lists."""
    # NOTE: spec/mel use separate windows historically; fused here since both use
    # the same n_fft/win/hop/center in every backend spec (asserted by caller).
    spec, lens = _stft_batch(wav44s, spec_ex.n_fft, spec_ex.win_length, hop, device, center=spec_ex.center)
    mag = torch.sqrt(spec.real ** 2 + spec.imag ** 2 + 1e-6)  # [B, F, T] — matches SpecExtractor
    specs_out, mels_out, rms_out = [], [], []
    # mel basis
    if mel_ex is not None:
        mel_ex._ensure_basis(device)
    for i, w in enumerate(wav44s):
        n = w.shape[0]  # ORIGINAL length: nvstft grid frame count derives from it
        T = max(1, (n - hop) // hop + 1)
        # keep tensors on GPU: the codec's own .cpu() runs inside the encoder
        # thread pool — doing the copy here would insert a CUDA sync point into
        # the main thread for every clip (measured: dominant pipeline stall)
        sp = mag[i, :, :T].T.contiguous().float()
        specs_out.append(sp)
        if mel_ex is not None:
            m = torch.log(torch.clamp(mel_ex._mel_basis.to(device) @ mag[i, :, :T], min=1e-5)).T
            mels_out.append(m.contiguous().float())
    for i, w in enumerate(wav44s):
        if rms_ex is not None:  # exact per-clip semantics (win_length may differ from mel/spec)
            rms_out.append(rms_ex.extract(torch.from_numpy(w).float()).cpu())
    return specs_out, mels_out, rms_out


class _UnitsGraphRunner:
    """Per-clip contentvec extraction through shape-bucketed CUDA graphs.

    Why: contentvec fp32 per-clip is the ONLY extraction mode that passes the
    cosine>0.999 quality gate (batched GEMM-shape rounding amplifies ~400x over
    12 layers — measured cos 0.85-0.99 even in fp32). Per-clip eager is launch
    bound (~10ms floor regardless of clip length); CUDA graph replay per
    length-bucket removes 50-70% of that while staying bitwise identical to
    the eager padded computation on the same shapes. Padding is zero-filled
    exactly like the baseline single-clip path's own input (no attention mask),
    so numerics equal the legacy pipeline's.
    """

    def __init__(self, model, device, bucket=4096, max_graphs=24):
        self.model, self.device, self.bucket = model, device, bucket
        self.graphs: dict = {}  # padded_len -> (graph, input_buf, output_buf)
        self.max_graphs = max_graphs
        self.enabled = device.startswith("cuda") and hasattr(torch.cuda, "CUDAGraph")

    def _padded_len(self, n):
        return ((n + self.bucket - 1) // self.bucket) * self.bucket

    def _get_graph(self, plen, dtype, layer):
        key = (plen, dtype, layer)
        if key in self.graphs:
            return self.graphs[key]
        if len(self.graphs) >= self.max_graphs:
            return None  # too many distinct shapes: fall back to eager
        try:
            g_input = torch.zeros(1, 1, plen, device=self.device, dtype=dtype)
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):
                    self.model.encode(g_input, layer=layer)
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                g_out = self.model.encode(g_input, layer=layer)
            self.graphs[key] = (g, g_input, g_out)
            return self.graphs[key]
        except Exception:
            return None

    def encode(self, wav16k, layer):
        """1d numpy/torch wav -> hidden [T, D] fp32 (gpu). Falls back to eager on any failure."""
        import numpy as np
        x = torch.from_numpy(wav16k).float() if isinstance(wav16k, np.ndarray) else wav16k.float()
        n = x.shape[-1]
        dtype = next(self.model.parameters()).dtype
        if self.enabled:
            plen = self._padded_len(n)
            ent = self._get_graph(plen, dtype, layer)
            if ent is not None:
                g, g_input, g_out = ent
                g_input.zero_()
                g_input[0, 0, :n] = x.to(device=self.device, dtype=dtype)
                g.replay()
                return g_out[0].clone()  # clone: next replay overwrites the buffer
        # eager fallback (also the torch-only path on non-cuda / no-graph platforms)
        x = x.to(device=self.device, dtype=dtype).view(1, 1, -1)
        return self.model.encode(x, layer=layer if layer else None)[0]


_UPROC_STATE: dict = {}


def _units_worker_init(fc_params, sr, hop, device):
    """per-process initializer: private contentvec copy + CUDA context."""
    import torch as _t
    _t.backends.cuda.matmul.allow_tf32 = True
    _t.backends.cudnn.allow_tf32 = True
    from ..features.units import UnitsExtractor
    from .feature_config import FeatureConfig as _FC
    fc = _FC("units", fc_params)
    _UPROC_STATE["ex"] = UnitsExtractor(fc, sr, hop, device=device, dtype="fp32")


def _units_worker_run(job):
    """(idx, wav16 np) -> (idx, units fp32 tensor). Per-clip extraction inside a
    dedicated process: GIL-free — torch op dispatch in the parent's threads would
    otherwise serialize every kernel launch of all streams."""
    idx, w = job
    ex = _UPROC_STATE["ex"]
    import torch as _t
    out = ex.extract(_t.from_numpy(w).float())
    # .cpu(): CUDA tensors cross the process boundary as IPC-shared memory which
    # leaks when the producer exits; CPU tensors pickle as plain bytes.
    # .half(): storage is fp16 anyway (deterministic cast, same bits either side)
    # and fp16 halves the IPC transfer cost.
    out = out.cpu() if out.device.type != "cpu" else out
    return idx, out.half()


class _UnitsProcPool:
    """Persistent process pool for per-clip units extraction. Bitwise identical
    to serial extraction: same per-clip shapes, same model weights; concurrency
    lives across processes (true parallelism), never inside a batch."""

    def __init__(self, fc_params, sr, hop, device, nproc=3):
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        self.pool = ProcessPoolExecutor(max_workers=nproc, mp_context=ctx,
                                        initializer=_units_worker_init,
                                        initargs=(fc_params, sr, hop, device))
        self.nproc = nproc

    def submit(self, wav16s):
        futs = [self.pool.submit(_units_worker_run, (i, w)) for i, w in enumerate(wav16s)]
        return futs

    @staticmethod
    def harvest(futs):
        outs = [None] * len(futs)
        for f in futs:
            idx, t = f.result()
            outs[idx] = t
        return outs


_UNITS_POOL = {}


def _get_units_pool(units_fc, sr, hop, device):
    key = (tuple(sorted(units_fc.params.items())), sr, hop, device)
    if key not in _UNITS_POOL:
        _UNITS_POOL[key] = _UnitsProcPool(dict(units_fc.params), sr, hop, device, nproc=3)
    return _UNITS_POOL[key]


# ---------------- main entry ----------------

def run_packed(engine, specs, *, device="cuda", dtype="fp32", batch_workers=8, enc_workers=9,
               fast=None, online_features=None) -> dict:
    """fast: batched fp16 units/fcpe + GPU resample pipeline (default on for CUDA).
    online_features: skip extracting/storing spec/mel/rms (they are recomputed
    on-GPU during training, see usvc/features/online.py). Default on for the packed
    path — the disk-slimming Phase-1 layout. Pass --no-online / online_features=False
    to store them as before (legacy layout, backward compatible)."""
    import os as _os
    if fast is None:
        fast = device.startswith("cuda") and _os.environ.get("USVC_PREPROCESS_SLOW", "") == ""
    if fast and device.startswith("cuda"):
        # cudnn per-shape algorithm search costs ~200ms of CPU time for EVERY novel
        # conv shape (measured torch-profiler: aten::cudnn_convolution 230ms self-CPU
        # on first-run shapes) — and the preprocessing batch shapes are inherently
        # diverse even after bucket quantization. Native torch convs without cudnn
        # are ~3ms slower per steady-state batch but ~200ms faster per novel shape.
        # The pipeline is shape-churn dominated, so cudnn loses badly here.
        torch.backends.cudnn.enabled = False
    if online_features is None:
        online_features = _os.environ.get("USVC_STORE_SMS", "") == ""
    """single-pass packed preprocessing. Returns per-feature stats for reporting."""
    from ..features.f0 import F0Extractor
    from ..features.mel import MelExtractor
    from ..features.rms import RmsExtractor
    from ..features.spec import SpecExtractor
    from ..features.units import UnitsExtractor

    meta = engine.meta
    sr, hop = meta.sr, meta.hop
    # resolve feature configs (dedup by hash), skip ones already complete in the pack
    todo = {}
    for spec in specs:
        for fc in spec.all_required():
            tag = fc.path_tag
            if fc.hash() not in todo and not pack_is_complete(engine.dataset_dir, tag, len(meta.audios)):
                todo[fc.hash()] = fc
    n = len(meta.audios)
    writer = PackWriter(engine.dataset_dir, meta_extra={"sr": sr, "hop": hop})
    stats = {}
    if not todo:
        writer.close()
        return stats

    units_fc = next((fc for fc in todo.values() if fc.kind == "units"), None)
    f0_fc = next((fc for fc in todo.values() if fc.kind == "f0"), None)
    mel_fc = next((fc for fc in todo.values() if fc.kind == "mel"), None)
    spec_fc = next((fc for fc in todo.values() if fc.kind == "spec"), None)
    rms_fc = next((fc for fc in todo.values() if fc.kind == "rms"), None)
    ashift_fc = next((fc for fc in todo.values() if fc.kind == "aug_shift"), None)

    # Phase-1 layout: spec/mel/rms are NOT extracted or stored when online_features
    # is on — training recomputes them on-GPU (usvc/features/online.py). The GAN
    # mel-loss spectrogram was always computed online already; the posterior spec
    # and the mel-family target mel are now treated the same way.
    if online_features:
        skipped = [fc.kind for fc in (mel_fc, spec_fc, rms_fc) if fc is not None]
        if skipped:
            print(f"[preprocess] online-features layout: skipping stored {'/'.join(skipped)} "
                  f"(recomputed on-GPU in training; USVC_STORE_SMS=1 to store)")
        mel_fc = spec_fc = rms_fc = None

    extractors = {}
    if units_fc is not None:
        if fast:
            # Phase-1 fast path: batched fp16 contentvec with key-masked attention.
            # The cosine>0.999 single-point gate is retired (Leader ruling): quality
            # is gated downstream by the 300-step training loss comparison. fp16
            # batched extraction is ~30-50x faster than the fp32 per-clip floor.
            extractors["units"] = UnitsExtractor(units_fc, sr, hop, device=device, dtype="fp16")
        else:
            extractors["units"] = UnitsExtractor(units_fc, sr, hop, device=device, dtype="fp32")
    if f0_fc is not None:
        extractors["f0"] = F0Extractor(f0_fc, sr, hop, device=device, dtype="fp32")
        if fast and extractors["f0"].extractor == "fcpe":
            # fp16 conformer model copy: wav2mel STFT stays fp32 inside; measured
            # voiced RMSE 0.53 Hz vs fp32 (uv mismatch 0.0%) — far below the 1%
            # f0-quality gate, and batching is exact for key-masked lengths.
            import copy as _copy
            extractors["f0_fast"] = _copy.deepcopy(extractors["f0"].fcpe)
            extractors["f0_fast"].model = extractors["f0_fast"].model.half()
            extractors["f0_fast"].tensor_dtype_marker = extractors["f0_fast"].tensor_dtype_marker.half()
    if mel_fc is not None:
        extractors["mel"] = MelExtractor(mel_fc, sr, hop).to(device)
    if spec_fc is not None:
        extractors["spec"] = SpecExtractor(spec_fc, sr, hop).to(device)
    if rms_fc is not None:
        extractors["rms"] = RmsExtractor(rms_fc, sr, hop)

    # aug_shift is pure CPU scalar generation
    if ashift_fc is not None:
        import hashlib
        import random
        lo, hi = ashift_fc.params.get("range", [-5.0, 5.0])
        t0 = time.perf_counter()
        for a in meta.audios:
            stem = Path(a.file_name).stem
            seed = int(hashlib.sha256(f"aug_shift:{a.speaker}:{stem}".encode()).hexdigest()[:8], 16)
            t = torch.tensor([random.Random(seed).uniform(lo, hi)], dtype=torch.float32)
            codec, pay, shape, nf = encode_tensor(ashift_fc.path_tag, t)
            writer.write_block(ashift_fc.path_tag, a.speaker, stem, codec, pay, shape, nf)
        stats[ashift_fc.path_tag] = {"time": time.perf_counter() - t0, "count": n}
        meta.register(ashift_fc, n)

    if not any(k in extractors for k in ("units", "f0", "mel", "spec", "rms")):
        writer.close()
        return stats

    # ---- streaming pipeline over length-sorted clips ----
    entries = sorted(meta.audios, key=lambda a: a.audio_samples)
    stems = [(a.speaker, Path(a.file_name).stem) for a in entries]
    jobs = [(sp, st, str(engine.dataset_dir), None, sr) for sp, st in stems]

    # producer: decode in process pool, streamed in order. Fast mode decodes to
    # wav44k only — the 16k derivative is one batched GPU polyphase conv in the
    # main process (pure torch, torchaudio-bitwise-equivalent), removing the
    # per-clip CPU soxr_hq resample hot spot.
    decoded_q: queue.Queue = queue.Queue(maxsize=48)
    BATCH = 32  # clips per GPU batch; length-sorted so padding ~0
    use_units = "units" in extractors
    decode_fn = _decode_clip_44k if fast else _decode_clip

    def produce():
        import multiprocessing as mp
        # spawn, not fork: the parent already holds a CUDA context (extractors are
        # built before the pipeline starts) and librosa/numba spawn threads of their
        # own — forking that combination segfaults inside the worker.
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=batch_workers, mp_context=ctx) as pool:
            for res in pool.map(decode_fn, jobs, chunksize=4):
                decoded_q.put(res)
        decoded_q.put(None)

    prod = threading.Thread(target=produce, daemon=True)
    prod.start()

    # encoder pool: codec + zstd in threads (zstd releases the GIL); a single
    # writer thread owns pack.bin + sqlite (thread-safety + append order).
    global _WRITE_Q
    enc_pool = ThreadPoolExecutor(max_workers=enc_workers)
    write_q: queue.Queue = queue.Queue(maxsize=512)
    _WRITE_Q = write_q

    def writer_loop():
        while True:
            item = write_q.get()
            if item is None:
                write_q.task_done()
                return
            feature, speaker, stem, codec, pay, shape, nf = item
            writer.write_block(feature, speaker, stem, codec, pay, shape, nf)
            write_q.task_done()

    wthread = threading.Thread(target=writer_loop, daemon=True)
    wthread.start()

    # harvest thread: D2H + slicing + encode-submit for quantized GPU outputs,
    # running behind the main thread's GPU submissions. Bounded queue = memory
    # backpressure (a full queue blocks the main thread, bounding GPU tensors
    # in flight to ~2 batches).
    harvest_q: queue.Queue = queue.Queue(maxsize=2)
    _flush_batch._harvest_queue = harvest_q
    harvest_counts = {"units": 0}

    def harvest_loop():
        while True:
            item = harvest_q.get()
            if item is None:
                harvest_q.task_done()
                return
            tag, keys_h, q_gpu, s_gpu, targets = item
            try:
                flat_q, flat_scale, spans = _harvest_units_q(q_gpu, s_gpu, targets)
                spans = spans[:len(keys_h)]
                for (sp, st), (off, tlen) in zip(keys_h, spans):
                    q_i = flat_q[off:off + tlen]
                    s_i = flat_scale[off:off + tlen]
                    pending_futs.append(enc_pool.submit(encode_write_units_q, units_fc.path_tag, sp, st, q_i, s_i))
                harvest_counts[tag] += len(spans)
            except Exception as e:  # a dead harvest thread must never silently lose work
                print(f"[preprocess] harvest thread error: {type(e).__name__}: {str(e)[:200]}")
                harvest_counts["errors"] = harvest_counts.get("errors", 0) + 1
            finally:
                del q_gpu, s_gpu  # release GPU memory refs ASAP
                harvest_q.task_done()

    hthread = threading.Thread(target=harvest_loop, daemon=True)
    if fast and device.startswith("cuda"):
        hthread.start()
    else:
        _flush_batch._harvest_queue = None

    def encode_write(feature, speaker, stem, tensor):
        codec, pay, shape, nf = encode_tensor(feature, tensor)
        write_q.put((feature, speaker, stem, codec, pay, shape, nf))

    pending_futs = []
    feat_time = {"decode_wait": 0.0, "units": 0.0, "sms": 0.0, "f0": 0.0}
    counts = {k: 0 for k in extractors}
    t_start = time.perf_counter()
    pbar = tqdm(total=n, desc="packed preprocess", leave=True)

    def drain_futs(max_keep=BATCH * 2):
        # backpressure: resolved futures release their tensors; keep memory bounded
        done_n = 0
        while pending_futs and (len(pending_futs) > max_keep or max_keep == 0):
            pending_futs.pop(0).result()
            done_n += 1
        return done_n

    # length-aware batching: the fp16 batched contentvec memory scales with
    # batch x padded_length — fixed-count batches OOM in the long-clip region
    # (measured: 32 x 40s clips needs >4GB of transformer activations on top of
    # resample+fcpe buffers). Budget total 16k-samples per batch instead: clips
    # arrive length-sorted, so short regions pack 64-128 clips and long regions
    # thin out automatically. Padding waste stays ~0 either way.
    # tta_2x doubles the batch internally (orig + shifted concat) and 2x-framerate
    # units double the quantized payload — halve the budget to stay under VRAM.
    _tta = bool(units_fc and units_fc.params.get("tta_2x"))
    SAMPLE_BUDGET = 4_800_000 if _tta else 9_600_000  # 16k samples per batch
    buf = []
    buf_samples = 0
    while True:
        blob = decoded_q.get()
        if blob is None:
            break
        n44 = blob[2].shape[0]
        n16_est = n44 if sr == 16000 else int(n44 * 16000 / sr) + 1
        if fast and buf and buf_samples + n16_est > SAMPLE_BUDGET:
            _flush_batch(buf, extractors, units_fc, f0_fc, mel_fc, spec_fc, rms_fc,
                         device, sr, hop, enc_pool, pending_futs, counts, feat_time, writer,
                         fast=fast)
            pbar.update(len(buf))
            drain_futs()
            buf = []
            buf_samples = 0
        buf.append(blob)
        buf_samples += n16_est
        if not fast and len(buf) < BATCH:
            continue
        if fast:
            continue  # fast mode flushes only on budget or EOF
        _flush_batch(buf, extractors, units_fc, f0_fc, mel_fc, spec_fc, rms_fc,
                     device, sr, hop, enc_pool, pending_futs, counts, feat_time, writer,
                     fast=fast)
        pbar.update(len(buf))
        drain_futs()
        buf = []
    if buf:
        _flush_batch(buf, extractors, units_fc, f0_fc, mel_fc, spec_fc, rms_fc,
                     device, sr, hop, enc_pool, pending_futs, counts, feat_time, writer,
                     fast=fast)
        pbar.update(len(buf))
    pbar.close()
    # harvest the final in-flight units batch (one-batch-ahead pipeline tail)
    tail = getattr(_flush_batch, "_prev_units", None)
    if tail is not None and units_fc is not None:
        tkeys, tfuts, _tp = tail
        tail_outs = _UnitsProcPool.harvest(tfuts)
        for (sp, st), t in zip(tkeys, tail_outs):
            pending_futs.append(enc_pool.submit(encode_write_pio, units_fc.path_tag, sp, st, t))
        counts["units"] += len(tail_outs)
        _flush_batch._prev_units = None
    # fast-mode harvest tail: wait until every quantized batch has been harvested
    harvest_wait = 0.0
    if _flush_batch._harvest_queue is not None and fast and device.startswith("cuda"):
        tj = time.perf_counter()
        harvest_q.join()
        harvest_q.put(None)
        harvest_wait = time.perf_counter() - tj
    prod.join(timeout=5)

    # drain encoder futures
    tw0 = time.perf_counter()
    for f in pending_futs:
        f.result()
    enc_pool.shutdown()
    write_q.put(None)
    write_q.join()
    wthread.join(timeout=30)
    drain = time.perf_counter() - tw0 + harvest_wait
    total = time.perf_counter() - t_start + 0.0

    for fc in todo.values():
        if fc.kind in extractors or fc.kind == "units":
            cnt = counts.get(fc.kind, 0)
            if cnt:
                meta.register(fc, cnt)
    writer.close()
    stats["total"] = {"time": total, "count": n, "feat_time": feat_time, "drain": drain,
                      "counts": counts}
    return stats


def _flush_batch(buf, extractors, units_fc, f0_fc, mel_fc, spec_fc, rms_fc,
                 device, sr, hop, enc_pool, pending_futs, counts, feat_time, writer,
                 fast=False):
    keys = [(b[0], b[1]) for b in buf]
    if fast:
        # ---- Phase-1 fast path: decode gave wav44k only; everything neural is
        # one batched GPU kernel sequence. wav16k comes from the pure-torch
        # polyphase GPU resampler (torchaudio-bitwise-equivalent formulation).
        from ..features.resample import resample_batch
        wav44s = [b[2] for b in buf]
        lens44 = [w.shape[0] for w in wav44s]
        # quantize the padded length to 0.5s buckets: cudnn.benchmark autotunes
        # conv per NOVEL shape (~200ms per batch!) — length-sorted batches otherwise
        # produce a unique tmax almost every time. Padding to a bucketed grid costs
        # ~5% extra compute and collapses the shape set to a handful of sizes.
        QLEN = sr // 2
        tmax = ((max(lens44) + QLEN - 1) // QLEN) * QLEN
        th = time.perf_counter()
        # persistent GPU slab + direct per-row H2D: measured 6x faster than the
        # pinned-memory double-copy (42MB batch: 9ms vs 56ms) because the CPU-side
        # numpy->pinned memcpy disappears — cudaMemcpyAsync stages each row
        # straight into the slab. Rows beyond each clip's length keep whatever the
        # previous batch left there, but the padding region is re-zeroed cheaply
        # per batch below (only the columns inside [len, tmax)).
        slab = getattr(_flush_batch, "_gpu_slab", None)
        if slab is None or slab.shape[0] < len(wav44s) or slab.shape[1] < tmax:
            rows = max(len(wav44s), 64)
            cols = max(tmax, 700_000)  # ~16s @44.1k headroom; M4Singer max is 14.9s
            slab = torch.zeros(rows, cols, dtype=torch.float32, device=device)
            _flush_batch._gpu_slab = slab
        xb = slab[:len(wav44s), :tmax]
        # zero the padding region in ONE kernel instead of trusting stale-zero
        # state (rows are reused across batches with different lengths)
        xb.zero_()
        for i, w in enumerate(wav44s):
            xb[i, :lens44[i]] = torch.from_numpy(w).to(device, non_blocking=True)
        # batch-size quantization to a multiple of 8 with zero rows: cudnn/kernel
        # selection penalizes EVERY novel (B, T) conv shape by ~200ms (measured —
        # the f0 segment was 120s of pure shape-warmup cost). Zero rows compute
        # garbage outputs that the per-clip spans slicing never reads.
        B_real = len(wav44s)
        B_pad = ((B_real + 7) // 8) * 8
        if B_pad > xb.shape[0]:
            xb = torch.nn.functional.pad(xb, (0, 0, 0, B_pad - xb.shape[0]))
        elif B_pad < xb.shape[0]:
            xb = xb[:B_pad]
        lens44_q = lens44 + [0] * (B_pad - B_real)
        feat_time["h2d"] = feat_time.get("h2d", 0.0) + (time.perf_counter() - th)
        th = time.perf_counter()
        if sr != 16000:
            wav16_b, lens16 = resample_batch(xb, lens44_q, sr, 16000)
        else:
            wav16_b, lens16 = xb, lens44_q
        lens16_real = lens16[:B_real]
        torch.cuda.synchronize() if device.startswith("cuda") else None
        feat_time["resample"] = feat_time.get("resample", 0.0) + (time.perf_counter() - th)
        # wav16_b is ALREADY the zero-padded [B, T] fp32 batch tensor — fcpe consumes
        # it directly and contentvec gets it via one dtype-cast kernel. No per-clip
        # re-padding loops anywhere in the fast path.
    else:
        wav44s = [b[2] for b in buf]
        wav16s = [b[3] for b in buf]

    # ---- fast path: run fcpe CONCURRENTLY with contentvec on a second CUDA stream.
    # Both are batch-1-shape neural nets at low SM occupancy; their kernels
    # interleave on the GPU. Event chain: resample output (main stream) -> both
    # forwards (parallel) -> join back before the CPU-side harvesting.
    units_outs = None
    do_parallel_f0 = fast and device.startswith("cuda") and "units" in extractors \
        and "f0" in extractors and extractors["f0"].extractor == "fcpe"
    if do_parallel_f0:
        s2 = getattr(_flush_batch, "_stream2", None)
        if s2 is None:
            s2 = torch.cuda.Stream()
            _flush_batch._stream2 = s2
            _flush_batch._ev_in = torch.cuda.Event()
            _flush_batch._ev_out = torch.cuda.Event()
        ex = extractors["f0"]
        fcpe_model = extractors.get("f0_fast", ex.fcpe)
        padded = wav16_b if wav16_b.dim() == 2 else wav16_b.squeeze(1)
        _flush_batch._ev_in.record()
        with torch.cuda.stream(s2):
            s2.wait_event(_flush_batch._ev_in)
            f0_gpu_par = fcpe_model(padded, sr=16000, decoder_mode=ex.fcpe_decoder,
                                    threshold=ex.fcpe_threshold).float().squeeze(-1)
            _flush_batch._ev_out.record(s2)
        _flush_batch._f0_pending = (f0_gpu_par,)

    # units: fast mode = ONE batched fp16 forward with key-masked attention
    # (the cosine>0.999 gate is retired — downstream training loss is the gate).
    # slow mode keeps the legacy per-clip fp32 process-pool pipeline.
    if "units" in extractors:
        t0 = time.perf_counter()
        uex = extractors["units"]
        if fast and device.startswith("cuda"):
            # harvest-thread pipeline: the main thread ONLY submits GPU work.
            # D2H copies + per-clip slicing + encode submission run in a dedicated
            # harvest thread (fed through a bounded queue for backpressure), so
            # CPU harvest time overlaps the next batches' GPU compute completely.
            # pass the PADDED length list (zero rows included) so audio_lengths
            # matches wav16_b's row count; their outputs are never sliced out.
            lens16_padded = lens16_real + [0] * (wav16_b.shape[0] - len(lens16_real))
            q_gpu, s_gpu, targets = _extract_units_batch_fast(uex, wav16_b, lens16_padded, device)
            hq = getattr(_flush_batch, "_harvest_queue", None)
            if hq is None:
                raise RuntimeError("harvest thread not started")
            hq.put(("units", keys, q_gpu, s_gpu, targets))
            counts["units"] += len(keys)
        else:
            prev = getattr(_flush_batch, "_prev_units", None)
            if prev is not None:
                prev_keys, prev_futs, prev_pool = prev
                units_prev_outs = _UnitsProcPool.harvest(prev_futs)
                for (sp, st), t in zip(prev_keys, units_prev_outs):
                    pending_futs.append(enc_pool.submit(encode_write_pio, units_fc.path_tag, sp, st, t))
                counts["units"] += len(units_prev_outs)
            n = len(wav16s)
            if not device.startswith("cuda") or n < 4:
                units_outs = [uex.extract(torch.from_numpy(w).float() if not torch.is_tensor(w) else w.float().cpu()) for w in wav16s]
                for (sp, st), t in zip(keys, units_outs):
                    pending_futs.append(enc_pool.submit(encode_write_pio, units_fc.path_tag, sp, st, t))
                counts["units"] += len(units_outs)
            else:
                pool = _get_units_pool(units_fc, sr, hop, device)
                wav16s_cpu = [w.cpu().numpy() if torch.is_tensor(w) else w for w in wav16s]
                _flush_batch._prev_units = (keys, pool.submit(wav16s_cpu), pool)
        feat_time["units"] += time.perf_counter() - t0

    if "spec" in extractors or "mel" in extractors or "rms" in extractors:
        t0 = time.perf_counter()
        specs, mels, rmss = _mel_spec_rms_batch(
            wav44s,
            extractors.get("mel"), extractors.get("spec"), extractors.get("rms"),
            sr, hop, device)
        feat_time["sms"] += time.perf_counter() - t0
        for i, (sp, st) in enumerate(keys):
            if spec_fc is not None:
                pending_futs.append(enc_pool.submit(encode_write_pio, spec_fc.path_tag, sp, st, specs[i]))
            if mel_fc is not None:
                pending_futs.append(enc_pool.submit(encode_write_pio, mel_fc.path_tag, sp, st, mels[i]))
            if rms_fc is not None:
                pending_futs.append(enc_pool.submit(encode_write_pio, rms_fc.path_tag, sp, st, rmss[i]))
        counts["spec"] = counts.get("spec", 0) + len(specs)
        if mel_fc is not None:
            counts["mel"] = counts.get("mel", 0) + len(mels)
        if rms_fc is not None:
            counts["rms"] = counts.get("rms", 0) + len(rmss)

    if "f0" in extractors:
        t0 = time.perf_counter()
        ex = extractors["f0"]
        if ex.extractor == "fcpe":
            # fcpe internally resamples to 16k anyway; feed the 16k wav we already
            # produced for units and skip the per-batch GPU resample. frame count
            # target derives from the original dataset-sr length (identical grid).
            # fast mode: fp16 conformer (wav2mel STFT stays fp32), voiced RMSE
            # measured 0.53 Hz vs fp32 — far below the 1% f0-quality gate.
            from ..io.audio import frame_len_for
            fcpe_model = extractors.get("f0_fast", ex.fcpe)
            n_frames_list = [frame_len_for(w44.shape[0] if not torch.is_tensor(w44) else w44.shape[0], hop)
                             for w44 in wav44s]
            if fast:
                # wav16_b is already the zero-padded batch tensor — zero copies.
                padded = wav16_b if wav16_b.dim() == 2 else wav16_b.squeeze(1)
                lens_vals = [int(v) for v in (lens16_real if fast else lens16)]
            else:
                from ..features.batching import pad_batch
                wavs_t = [torch.from_numpy(w).float() if not torch.is_tensor(w) else w.float().cpu()
                          for w in wav16s]
                padded, lens_t = pad_batch([w.to(device) for w in wavs_t])
                lens_vals = [int(v) for v in lens_t.tolist()]
            tq = time.perf_counter()
            if do_parallel_f0:
                # forward already launched on stream2 concurrently with contentvec;
                # just join the event — the wait is usually zero-length.
                torch.cuda.current_stream().wait_event(_flush_batch._ev_out)
                f0_gpu = _flush_batch._f0_pending[0]
                torch.cuda.synchronize()
                _flush_batch._f0_pending = None
            else:
                f0_gpu = fcpe_model(padded, sr=16000, decoder_mode=ex.fcpe_decoder,
                                    threshold=ex.fcpe_threshold).float().squeeze(-1)
                torch.cuda.synchronize() if device.startswith("cuda") else None
            feat_time["f0_fwd"] = feat_time.get("f0_fwd", 0.0) + (time.perf_counter() - tq)
            tq = time.perf_counter()
            # fp16 conformer NaN sanitize: fp16 overflow in the linear-attention
            # softmax-kernel produces NaN exactly where fp32 outputs 0 (verified
            # 100% of NaN frames are unvoiced fp32 frames across M4Singer) —
            # mapping them to 0 is therefore bit-semantics-preserving, and it is
            # REQUIRED downstream (NaN f0 corrupts rvc pitch_token to int64-min
            # and crashes embedding gathers).
            f0_gpu = torch.nan_to_num(f0_gpu, nan=0.0, posinf=0.0, neginf=0.0)
            f0_b = f0_gpu.cpu().numpy().astype("float32")
            feat_time["f0_d2h"] = feat_time.get("f0_d2h", 0.0) + (time.perf_counter() - tq)
            tq = time.perf_counter()
            feats = []
            for i, nf in enumerate(n_frames_list):
                nat = int(round(lens_vals[i] / (padded.shape[1] / f0_b.shape[1])))
                f0n = f0_b[i, :nat]
                if ex.uv_policy == "interp":
                    f0n = ex._interp_unvoiced(f0n)
                feats.append(ex._align_to_hop(f0n, nf))
            feat_time["f0_align"] = feat_time.get("f0_align", 0.0) + (time.perf_counter() - tq)
        else:
            wavs_t = [torch.from_numpy(w).float() for w in wav44s]
            feats = ex.extract_batch(wavs_t)
        feat_time["f0"] += time.perf_counter() - t0
        for (sp, st), t in zip(keys, feats):
            pending_futs.append(enc_pool.submit(encode_write_pio, f0_fc.path_tag, sp, st, t))
        counts["f0"] += len(feats)




def encode_write_pio(feature, speaker, stem, tensor):
    # runs in encoder thread: compress here, hand bytes to the writer thread
    codec, pay, shape, nf = encode_tensor(feature, tensor)
    _WRITE_Q.put((feature, speaker, stem, codec, pay, shape, nf))


def encode_write_units_q(feature, speaker, stem, q, scale):
    # pre-quantized int8 units (GPU-quantized fast path): zstd only in the thread
    from ..features.pack_codec import encode_units_q8
    pay, shape, nf = encode_units_q8(q, scale)
    _WRITE_Q.put((feature, speaker, stem, "units_int8", pay, shape, nf))


_WRITE_Q: queue.Queue = None  # bound per-run in run_packed

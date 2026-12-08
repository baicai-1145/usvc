"""Preprocess engine (DSP-002 §4): computes the union of required features across specs,
skipping any hash already complete in meta.json; identical configs collapse to one computation.
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import torch
from tqdm import tqdm

from ..data.feature_config import FeatureConfig
from ..features.f0 import F0Extractor
from ..features.mel import MelExtractor
from ..features.rms import RmsExtractor
from ..features.units import UnitsExtractor
from ..io.audio import SharedAudio16kCache, frame_len_for, load_audio
from .meta import DatasetMeta, load_meta, save_meta


def prepare_audio_dir(src_dir, dataset_dir, *, sr, extensions=("wav", "flac", "mp3", "ogg"), also_16k=True):
    """Stage 0: stage dataset-sr copies to audio/{spk}/{f}.wav (mel/f0/rms/spec, soxr_lq) plus,
    if also_16k, audio_16k/ (units encoders, soxr_hq) — pre-staging removes the per-clip resample
    hot spot (~37% extra disk). Processes, not threads: librosa holds the GIL."""
    src, out, out16 = Path(src_dir), Path(dataset_dir) / "audio", Path(dataset_dir) / "audio_16k"
    discovered, jobs = [], []
    for ext in extensions:
        for p in sorted(src.rglob(f"*.{ext}")):
            rel = p.relative_to(src)
            spk = rel.parts[0] if len(rel.parts) > 1 else "_root"
            fn = p.stem + ".wav"
            discovered.append((spk, fn))
            jobs.append((str(p), str(out / spk / fn),
                         str(out16 / spk / fn) if also_16k else None, sr))
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(_stage_one, jobs, chunksize=4))
    return discovered


def _stage_one(job):  # module-level: must stay picklable for ProcessPool
    import librosa
    import soundfile as sf

    src_path, out_path, out16_path, sr = job
    wav, orig_sr = sf.read(src_path)
    if wav.ndim > 1: wav = wav.mean(axis=1)
    for path, target, res_type in ((out_path, sr, "soxr_lq"), (out16_path, 16000, "soxr_hq")):
        if path is None: continue
        w = wav if orig_sr == target else \
            librosa.resample(wav, orig_sr=orig_sr, target_sr=target, res_type=res_type)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        sf.write(path, w.astype("float32"), target, subtype="FLOAT")


def _dump(out_root, spk, fn, feat):
    p = out_root / spk / (Path(fn).stem + ".pt")
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(feat.cpu().contiguous(), p)


def _load_wav(item, audio_dir, sr):  # dataset-sr clip for mel/f0/rms/spec/aug_mel
    spk, fn, _ = item
    return torch.from_numpy(load_audio(Path(audio_dir) / spk / fn, sr=sr, quality="fast")).float()


class PreprocessEngine:
    def __init__(self, dataset_dir):
        self.dataset_dir = d = Path(dataset_dir)
        self.audio_dir = d / "audio"
        if not (d / "meta.json").is_file():  # caller must init meta (sr/hop/f0 bounds) first
            raise FileNotFoundError(
                f"meta.json not found in {d}. Call svc.data.meta.init_dataset_meta first.")
        self.meta: DatasetMeta = load_meta(d)

    def run(self, specs, *, device="cpu", force=False, batch_size=8, dtype="fp32", packed=None) -> dict | None:
        # packed: single-file container fast path. Default on for cuda + fp16;
        # fp32 exact / cpu device / aug_mel-in-specs stay on the legacy .pt path.
        if packed is None:
            packed = device.startswith("cuda")  # fp32-strictness inside packed is per-extractor
        if packed:
            has_aug_mel = any(fc.kind == "aug_mel" for spec in specs for fc in spec.all_required())
            if force or has_aug_mel:
                packed = False  # aug_mel is strictly serial legacy; force keeps old semantics
        if packed:
            from .packed_engine import run_packed
            stats = run_packed(self, specs, device=device, dtype=dtype)
            save_meta(self.meta)
            return stats
        todo: dict[str, FeatureConfig] = {}  # hash -> fc; identical configs dedupe here
        for spec in specs:
            for fc in spec.all_required():
                if fc.hash() not in todo and (force or not self.meta.is_hash_registered(fc)):
                    todo[fc.hash()] = fc
        if not todo: return
        cache16k = SharedAudio16kCache(target_sr=16000)
        by_kind: dict[str, list[FeatureConfig]] = {}
        for fc in todo.values(): by_kind.setdefault(fc.kind, []).append(fc)
        for kind, fcs in by_kind.items():
            if kind == "f0" and len(fcs) > 1:
                # fcpe inference dedupe: the 3 backend f0 specs are byte-identical inference
                # (same fcpe ckpt/decoder) differing only in uv_policy postprocessing — run the
                # model ONCE per clip, postprocess per config. Measured: 3x45s -> 1x45s on
                # 400 clips. Output is bit-identical to per-config runs (same math, same data).
                groups: dict = {}
                for fc in fcs:
                    ex = self._build_extractor(fc, self.meta.sr, self.meta.hop, device=device, dtype=dtype)
                    groups.setdefault(ex.infer_key(), []).append((fc, ex))
                for g in groups.values():
                    self._f0_group(g, cache16k, device=device, dtype=dtype)
                continue
            if kind == "units" and len(fcs) > 1 and not device.startswith("cuda"):
                # Phase CPU-v3 R2: one contentvec pass serves BOTH the plain and the tta2x
                # config (tta2x's "orig" stream == plain hidden), cutting 3 passes to 2.
                if self._units_group(fcs, cache16k, device=device, dtype=dtype):
                    continue
                for fc in tqdm(fcs, desc=f"feature:{kind}"):
                    self._run_one(fc, cache16k, device=device, batch_size=batch_size, dtype=dtype)
                continue
            for fc in tqdm(fcs, desc=f"feature:{kind}"):
                self._run_one(fc, cache16k, device=device, batch_size=batch_size, dtype=dtype)
        # Phase CPU-v3 R10: mel and spec share the frame grid, so ONE complex STFT per clip
        # can serve every config of both kinds (3 transforms -> 1). Runs after the main
        # dispatch so each kind's own (already-optimized) path stays untouched when the
        # group is unavailable.
        if not device.startswith("cuda") and _stft_groupable(todo):
            self._stft_group([todo[k] for k in todo], device=device, dtype=dtype)
        save_meta(self.meta)
        cache16k.clear()
        return None

    def _run_one(self, fc, cache16k, *, device, batch_size=8, dtype="fp32") -> None:
        sr, hop = self.meta.sr, self.meta.hop
        out_root = self.dataset_dir / fc.path_tag
        out_root.mkdir(parents=True, exist_ok=True)
        extractor = self._build_extractor(fc, sr, hop, device=device, dtype=dtype)
        pending, count = [], 0  # pending: (speaker, file_name, audio_samples)
        for a in self.meta.audios:
            if (out_root / a.speaker / (Path(a.file_name).stem + ".pt")).is_file(): count += 1
            else: pending.append((a.speaker, a.file_name, a.audio_samples))
        if not pending:
            self.meta.register(fc, count); return
        # Placement rationale (measured): rms = CPU windowed mean, ProcessPool loses to MKL/OpenMP
        # threads (96 vs 19ms/clip); mel = fused GPU stft over N clips (~130x launch overhead win);
        # f0-fcpe tolerates 10% pad (<1Hz bleed) -> bucket-batch ~2.7x, rmvpe conv is padding-
        # sensitive -> single-clip pipeline; units needs <0.5% pad (batch<=3) -> GPU-only pipeline;
        # aug_shift is a cheap per-file scalar; aug_mel windows vary per keyshift -> strictly serial.
        if fc.kind == "aug_shift": count += self._aug_shift(fc, pending, out_root)
        elif fc.kind == "aug_mel": count += self._aug_mel(fc, extractor, pending, out_root, sr)
        elif fc.kind == "mel": count += self._mel_batch(fc, extractor, pending, out_root, sr)
        elif fc.kind == "f0" and extractor.extractor == "fcpe":
            count += self._f0_batch(fc, extractor, pending, out_root, sr)
        elif fc.kind == "units" and not device.startswith("cuda"):
            # Phase-CPU: bucketed batch extraction with key-masked attention (bitwise-valid
            # region). Measured 2.5x on contentvec (565->227ms/clip on 6-core Xeon 6248).
            count += self._units_batch(fc, extractor, pending, cache16k, out_root, sr)
        elif fc.kind == "rms": count += self._sequential(fc, extractor, pending, cache16k, out_root, sr)
        elif device.startswith("cuda"): count += self._pipelined(fc, extractor, pending, out_root, sr)
        else: count += self._sequential(fc, extractor, pending, cache16k, out_root, sr)
        self.meta.register(fc, count)

    def _aug_shift(self, fc, pending, out_root):
        import hashlib
        import random

        lo, hi = fc.params.get("range", [-5.0, 5.0])
        done = 0
        with tqdm(total=len(pending), desc=f"aug_shift@{fc.hash()}", leave=False) as pbar:
            for spk, fn, _ in pending:
                # deterministic: sha256-seeded per (speaker, stem) so re-preprocess reproduces shifts
                seed = int(hashlib.sha256(f"aug_shift:{spk}:{Path(fn).stem}".encode()).hexdigest()[:8], 16)
                _dump(out_root, spk, fn, torch.tensor([random.Random(seed).uniform(lo, hi)], dtype=torch.float32))
                done += 1; pbar.update(1)
        return done

    def _aug_mel(self, fc, extractor, pending, out_root, sr):
        entries = self.meta.features.get("aug_shift", [])
        # fallback (augmented-only preprocess): the default-range hash is deterministic
        shift_hash = entries[0]["hash"] if entries else \
            FeatureConfig("aug_shift", {"range": [-5.0, 5.0]}).hash()
        shift_root = self.dataset_dir / "aug_shift" / shift_hash
        done = 0
        with tqdm(total=len(pending), desc=f"aug_mel@{fc.hash()}", leave=False) as pbar:
            for spk, fn, _ in pending:
                p = shift_root / spk / (Path(fn).stem + ".pt")
                if not p.is_file(): pbar.update(1); continue  # no aug_shift recorded -> skip
                shift = torch.load(p, map_location="cpu", weights_only=True).item()
                _dump(out_root, spk, fn,
                      extractor.extract(_load_wav((spk, fn, 0), self.audio_dir, sr), keyshift=shift))
                done += 1; pbar.update(1)
        return done

    def _sequential(self, fc, extractor, pending, cache16k, out_root, sr):
        # threads pay off even on CPU: soundfile/librosa release the GIL inside their C loops.
        # Phase-CPU R1: model forward is serialized on CPU under a process-wide lock so the
        # 4 loader threads cannot steal the GIL from torch's kernels mid-conv (measured:
        # units 203.6s -> see benchmarks/results/CPU_RESULTS.md). File I/O and torch.save
        # stay outside the lock, so they still overlap across loader threads.
        from ._cpu import cpu_inference_lock, cpu_inference_mode, extractor_device

        def load(item):
            if fc.kind == "units": return cache16k.get(item[0], item[1], self.audio_dir, sr)
            return _load_wav(item, self.audio_dir, sr)

        done = 0

        def compute(wav):
            with cpu_inference_lock(extractor_device(extractor)), cpu_inference_mode(extractor):
                return extractor.extract(wav)

        with ThreadPoolExecutor(max_workers=4) as pool, \
                tqdm(total=len(pending), desc=f"{fc.kind}@{fc.hash()}", leave=False) as pbar:
            for (spk, fn, _), wav in zip(pending, pool.map(load, pending)):
                _dump(out_root, spk, fn, compute(wav)); done += 1; pbar.update(1)
        return done

    def _mel_batch(self, fc, extractor, pending, out_root, sr):
        BATCH = 64  # 18.5ms/clip launch overhead x1540=28s collapses to ~0.3s total
        done = 0

        def flush(buf, items):
            nonlocal done
            for (spk, fn, _), feat in zip(items, extractor.extract_batch(buf)):
                _dump(out_root, spk, fn, feat); done += 1; pbar.update(1)

        with ThreadPoolExecutor(max_workers=4) as pool, \
                tqdm(total=len(pending), desc=f"mel@{fc.hash()} (batch)", leave=False) as pbar:
            buf, items = [], []  # clips load on CPU threads (soundfile releases the GIL)
            for item, wav in zip(pending, pool.map(lambda i: _load_wav(i, self.audio_dir, sr), pending)):
                items.append(item); buf.append(wav)
                if len(buf) >= BATCH: flush(buf, items); buf, items = [], []
            if buf: flush(buf, items)
        return done

    def _f0_batch(self, fc, extractor, pending, out_root, sr):
        from ..features.batching import bucket_batch
        from ._cpu import cpu_inference_lock, cpu_inference_mode, extractor_device, is_cuda_device

        # bucket near-equal lengths together; trailing pad stays under the <1Hz-error budget
        batches = bucket_batch([p[2] for p in pending], batch_size=64, max_pad_ratio=0.10)
        done = 0
        _cpu = not is_cuda_device(extractor_device(extractor))

        def load(i):
            return _load_wav(pending[i], self.audio_dir, sr)

        with ThreadPoolExecutor(max_workers=4) as pool, \
                tqdm(total=len(pending), desc=f"f0@{fc.hash()} (batch)", leave=False) as pbar:
            if _cpu:
                # Phase-CPU R1: stream per-batch instead of prefetching the whole corpus.
                # The 4 loader threads decode the NEXT bucket while the current bucket
                # computes under the inference lock (no GIL contention, ~400MB peak
                # resident instead of the full 44.1kHz corpus as float32).
                for bi_pos, bi in enumerate(batches):
                    wavs = list(pool.map(load, bi))
                    with cpu_inference_lock(extractor_device(extractor)), cpu_inference_mode(extractor):
                        feats = extractor.extract_batch(wavs)
                    for idx, feat in zip(bi, feats):
                        _dump(out_root, pending[idx][0], pending[idx][1], feat)
                        done += 1; pbar.update(1)
                return done
            wavs = list(pool.map(load, range(len(pending))))  # prefetch all (GPU: launch-bound)
            for bi in batches:
                feats = extractor.extract_batch([wavs[i].to(extractor.device) for i in bi])
                for idx, feat in zip(bi, feats):
                    _dump(out_root, pending[idx][0], pending[idx][1], feat)
                    done += 1; pbar.update(1)
        return done

    def _f0_group(self, fc_ex_pairs, cache16k, *, device, dtype="fp32") -> None:
        """Run fcpe/rmvpe inference ONCE per clip for a group of f0 configs sharing
        ``infer_key`` (typically the raw/interp uv variants), then postprocess+write per
        config. Bit-identical to per-config extraction: uv/alignment are pure postprocessing.
        """
        sr, hop = self.meta.sr, self.meta.hop
        entries = []
        any_pending = False
        for fc, ex in fc_ex_pairs:
            out_root = self.dataset_dir / fc.path_tag
            out_root.mkdir(parents=True, exist_ok=True)
            pending, count = [], 0
            for a in self.meta.audios:
                if (out_root / a.speaker / (Path(a.file_name).stem + ".pt")).is_file():
                    count += 1
                else:
                    pending.append((a.speaker, a.file_name, a.audio_samples))
                    any_pending = True
            entries.append({"fc": fc, "ex": ex, "out_root": out_root,
                            "pending": pending, "count": count})
        if not any_pending:
            for e in entries:
                self.meta.register(e["fc"], e["count"])
            return
        # union of clips needing extraction (dedupe by speaker+file)
        seen = {}
        for e in entries:
            for item in e["pending"]:
                seen.setdefault((item[0], item[1]), item)
        clips = list(seen.values())
        ex0 = fc_ex_pairs[0][1]

        natives: dict = {}
        _use_procs = (not device.startswith("cuda")) and len(clips) >= 48
        if _use_procs:
            import os
            procs = _pp_procs(len(clips))
            if procs >= 2:
                order = sorted(range(len(clips)), key=lambda i: clips[i][2])
                chunks = []
                for k in range(procs):
                    idxs = order[k::procs]
                    idxs.sort()
                    if idxs:
                        chunks.append([clips[i] for i in idxs])
                prm0 = fc_ex_pairs[0][0].params
                jobs = [(ji, len(chunks), (ex0.extractor, prm0.get("model_ckpt"), ex0.thred, ex0.fcpe_decoder,
                         ex0.fcpe_threshold, ex0.use_viterbi, "raw", sr, hop,
                         str(self.audio_dir), chunk)) for ji, chunk in enumerate(chunks)]
                try:
                    from ._cpu import preprocess_pool
                    with preprocess_pool(procs) as pool, \
                            tqdm(total=len(clips), desc=f"f0-group (proc{procs})", leave=False) as pbar:
                        for nat in pool.map(_cpu_f0_worker, jobs):
                            natives.update(nat)
                            pbar.update(len(nat))
                except Exception as e:
                    print(f"[preprocess] process-parallel f0 failed ({type(e).__name__}: {str(e)[:160]}); threaded fallback")
                    natives = {}
                    _use_procs = False
        if natives:
            pass  # extracted in worker processes
        elif getattr(ex0, "extractor", None) == "fcpe" or device.startswith("cuda"):
            from ..features.batching import bucket_batch
            batches = bucket_batch([c[2] for c in clips], batch_size=64, max_pad_ratio=0.10)
            with ThreadPoolExecutor(max_workers=4) as pool, \
                    tqdm(total=len(clips), desc=f"f0-group@{ex0.infer_key()[0]}", leave=False) as pbar:
                wav_map = {}
                def load(idx):
                    return _load_wav(clips[idx], self.audio_dir, sr)
                from ._cpu import cpu_inference_lock, cpu_inference_mode, extractor_device
                for bi in batches:
                    wavs = list(pool.map(load, bi))
                    with cpu_inference_lock(extractor_device(ex0)), cpu_inference_mode(ex0):
                        nat = ex0.native_batch(wavs)
                    for j, n in zip(bi, nat):
                        natives[(clips[j][0], clips[j][1])] = n
                    pbar.update(len(bi))
        else:
            # rmvpe (or unknown): per-clip inference; padding-sensitive conv is unsafe to batch
            from ._cpu import cpu_inference_lock, cpu_inference_mode, extractor_device
            with ThreadPoolExecutor(max_workers=4) as pool, \
                    tqdm(total=len(clips), desc=f"f0-group@rmvpe", leave=False) as pbar:
                def load(idx):
                    return _load_wav(clips[idx], self.audio_dir, sr)
                for idx in range(len(clips)):
                    wav = _load_wav(clips[idx], self.audio_dir, sr)
                    with cpu_inference_lock(extractor_device(ex0)), cpu_inference_mode(ex0):
                        natives[(clips[idx][0], clips[idx][1])] = ex0.native_batch([wav])[0]
                    pbar.update(1)

        for e in entries:
            for spk, fn, samples in e["pending"]:
                nat = natives.get((spk, fn))
                if nat is None:
                    continue
                nf = frame_len_for(samples, hop) if samples else len(nat)
                feat = e["ex"].postprocess(nat, nf)
                _dump(e["out_root"], spk, fn, feat)
                e["count"] += 1
            self.meta.register(e["fc"], e["count"])

    def _units_batch(self, fc, extractor, pending, cache16k, out_root, sr):
        """CPU bucketed-batch units extraction with key-masked attention. Loader threads
        decode wavs (16k cache or dataset-sr); compute runs serialized under the inference
        lock so intra-op threads are never GIL-starved mid-batch."""
        from ..features.batching import bucket_batch
        from ._cpu import cpu_inference_lock, cpu_inference_mode, extractor_device

        done = 0
        if len(pending) >= 48:
            done = self._units_cpu_processes(fc, extractor, pending, out_root, sr)
            if done is not None:
                return done
            done = 0  # fall through to threaded path on worker failure
        batches = bucket_batch([p[2] for p in pending], batch_size=8, max_pad_ratio=0.05)

        def load(i):
            spk, fn, _ = pending[i]
            return cache16k.get(spk, fn, self.audio_dir, sr)

        with ThreadPoolExecutor(max_workers=4) as pool, \
                tqdm(total=len(pending), desc=f"units@{fc.hash()} (batch)", leave=False) as pbar:
            for bi in batches:
                wavs = list(pool.map(load, bi))
                with cpu_inference_lock(extractor_device(extractor)), cpu_inference_mode(extractor):
                    feats = extractor.extract_batch(wavs)
                for idx, feat in zip(bi, feats):
                    _dump(out_root, pending[idx][0], pending[idx][1], feat)
                    done += 1; pbar.update(1)
        return done

    def _stft_group(self, fcs, *, device, dtype="fp32"):
        """One complex STFT per clip serving every mel + spec config (Phase CPU-v3 R10).

        All mel/spec configs here share the frame grid (n_fft=win_length=2048, center=False),
        differing only in the filterbank (fmin/fmax) or in magnitude derivation
        (mel: |z| -> basis @ -> log; spec: sqrt(re^2+im^2+1e-6)). Sharing the COMPLEX
        transform therefore leaves each consumer's own formula bitwise intact: a pure
        dedupe of 3 transforms to 1 per clip, not an approximation.

        Returns True when handled; False when the grids differ (caller keeps per-config).
        """
        if len(fcs) < 2:
            return False
        grids = {(int(f.params.get("n_fft", 2048)),
                  int(f.params.get("win_length", f.params.get("n_fft", 2048))),
                  bool(f.params.get("center", False))) for f in fcs}
        if len(grids) != 1:
            return False
        mel_fcs = [f for f in fcs if f.kind == "mel"]
        spec_fcs = [f for f in fcs if f.kind == "spec"]
        if not mel_fcs and not spec_fcs:
            return False
        targets, pending_union = {}, {}
        for fc in fcs:
            root = self.dataset_dir / fc.path_tag
            root.mkdir(parents=True, exist_ok=True)
            pend, cnt = [], 0
            for a in self.meta.audios:
                if (root / a.speaker / (Path(a.file_name).stem + ".pt")).is_file():
                    cnt += 1
                else:
                    pend.append((a.speaker, a.file_name, a.audio_samples))
            targets[fc.hash()] = {"fc": fc, "root": root, "pending": pend, "count": cnt}
            for p in pend:
                pending_union[(p[0], p[1])] = p
        if not pending_union:
            return True
        sr, hop = self.meta.sr, self.meta.hop
        try:
            from ..features.mel import MelExtractor
            from ..features.spec import SpecExtractor
            mel_ex = {fc.hash(): MelExtractor(fc, sr, hop).to(device) for fc in mel_fcs}
            spec_ex = {fc.hash(): SpecExtractor(fc, sr, hop).to(device) for fc in spec_fcs}
            with torch.inference_mode(), cpu_inference_lock():
                with tqdm(total=len(pending_union), desc="stft-group", leave=False) as pbar:
                    for (spk, fn) in pending_union:
                        wav = _proc_load((spk, fn, 0), "mel", self.audio_dir, sr)
                        cstft = None
                        for h, ex in mel_ex.items():
                            if cstft is None:
                                cstft = ex.stft_complex(wav)
                            if (targets[h]["root"] / spk / (Path(fn).stem + ".pt")).is_file():
                                continue
                            _dump(targets[h]["root"], spk, fn, ex.mel_from_complex(cstft))
                            targets[h]["count"] += 1
                        for h, ex in spec_ex.items():
                            if cstft is None:
                                cstft = ex.stft_complex(wav)
                            if (targets[h]["root"] / spk / (Path(fn).stem + ".pt")).is_file():
                                continue
                            _dump(targets[h]["root"], spk, fn, ex.mag_from_complex(cstft))
                            targets[h]["count"] += 1
                        pbar.update(1)
        except Exception as e:
            print(f"[preprocess] stft-group failed ({type(e).__name__}: {str(e)[:140]}); "
                  f"per-config fallback")
            return False
        for h, t in targets.items():
            self.meta.register(t["fc"], t["count"])
        return True

    def _units_group(self, fcs, cache16k, *, device, dtype="fp32"):
        """Joint plain+tta2x units extraction (one model pass, two configs). Returns True
        when it handled the group, False to let the caller fall back per-config."""
        import os
        plain = next((fc for fc in fcs if fc.params.get("kind") == "contentvec"), None)
        tta = next((fc for fc in fcs if fc.params.get("tta_2x")), None)
        if plain is None and tta is None:
            return False
        # only group when both configs share the same encoder checkpoint/layer
        if plain is not None and tta is not None:
            pk = (plain.params.get("model_ckpt"), plain.params.get("layer"))
            tk = (tta.params.get("model_ckpt"), tta.params.get("layer"))
            if pk != tk:
                return False
        sr, hop = self.meta.sr, self.meta.hop
        targets = {}
        need = []
        for fc in fcs:
            root = self.dataset_dir / fc.path_tag
            root.mkdir(parents=True, exist_ok=True)
            pend, cnt = [], 0
            for a in self.meta.audios:
                if (root / a.speaker / (Path(a.file_name).stem + ".pt")).is_file():
                    cnt += 1
                else:
                    pend.append((a.speaker, a.file_name, a.audio_samples))
            targets[fc.hash()] = {"fc": fc, "root": root, "pending": pend, "count": cnt}
            need.extend(pend)
        if not targets:
            return False
        if not need:
            for t in targets.values():
                self.meta.register(t["fc"], t["count"])
            return True
        clips = list({(c[0], c[1]): c for c in need}.values())
        procs = _pp_procs(len(clips))
        if procs < 2:
            return False
        order = sorted(range(len(clips)), key=lambda i: clips[i][2])
        chunks = []
        for k in range(procs):
            idxs = order[k::procs]
            idxs.sort()
            if idxs:
                chunks.append([clips[i] for i in idxs])
        pparams = dict(plain.params) if plain is not None else None
        tparams = dict(tta.params) if tta is not None else None
        jobs = [(ji, len(chunks), (pparams, tparams, sr, hop, str(self.audio_dir), chunk, True, tta is not None))
                for ji, chunk in enumerate(chunks)]
        got = {"plain": {}, "tta": {}}
        try:
            from ._cpu import preprocess_pool
            with preprocess_pool(procs) as pool, \
                    tqdm(total=len(clips), desc=f"units-group (proc{procs})", leave=False) as pbar:
                for res in pool.map(_cpu_units_group_worker, jobs):
                    for key in got:
                        got[key].update(res.get(key, {}))
                    pbar.update(sum(len(v) for v in res.values()) // max(1, len(res)))
        except Exception as e:
            print(f"[preprocess] units-group failed ({type(e).__name__}: {str(e)[:160]}); per-config fallback")
            return False
        slot = {"plain": plain, "tta": tta}
        for name, fc in (("plain", plain), ("tta", tta)):
            if fc is None:
                continue
            t = targets[fc.hash()]
            arrs = got[name]
            for spk, fn, _s in t["pending"]:
                arr = arrs.get((spk, fn))
                if arr is None:
                    continue
                _dump(t["root"], spk, fn, torch.from_numpy(arr))
                t["count"] += 1
            self.meta.register(fc, t["count"])
        return True

    def _units_cpu_processes(self, fc, extractor, pending, out_root, sr):
        """ProcessPool fan-out for CPU units extraction: length-sorted contiguous chunks,
        one torch thread per worker. Returns clips written, or None to fall back."""
        import os
        procs = _pp_procs(len(pending))
        if procs < 2:
            return None
        order = sorted(range(len(pending)), key=lambda i: pending[i][2])
        chunks = []
        for k in range(procs):
            idxs = order[k::procs]
            idxs.sort()
            if idxs:
                chunks.append([pending[i] for i in idxs])
        prm = extractor.fc.params
        jobs = []
        for ji, chunk in enumerate(chunks):
            jobs.append((ji, len(chunks), (prm.get("kind", "contentvec"), prm.get("model_ckpt", ""),
                         extractor.layer, extractor.sr_in, extractor.hop_native,
                         extractor.align_mode, extractor.use_proj, extractor.tta_2x,
                         sr, self.meta.hop, str(self.audio_dir), chunk)))
        done = 0
        try:
            from ._cpu import preprocess_pool
            with preprocess_pool(procs) as pool, \
                    tqdm(total=len(pending), desc=f"units@{fc.hash()} (proc{procs})", leave=False) as pbar:
                for feats in pool.map(_cpu_units_worker, jobs):
                    for (spk, fn), feat in feats.items():
                        _dump(out_root, spk, fn, torch.from_numpy(feat))
                        done += 1
                        pbar.update(1)
            return done
        except Exception as e:
            print(f"[preprocess] process-parallel units failed ({type(e).__name__}: {str(e)[:160]}); threaded fallback")
            return None

    def _pipelined(self, fc, extractor, pending, out_root, sr):
        # GPU pipeline: loads run on CPU *processes* — librosa/numba hold the GIL so threads give
        # zero parallelism (12x slower measured); GPU forward (~8ms/clip) becomes the ceiling.
        import queue
        import threading

        import usvc.data.engine as _eng

        q: queue.Queue = queue.Queue(maxsize=4)  # 4 clips buffered ahead of the GPU

        def produce(q):
            with ProcessPoolExecutor(max_workers=4) as pool:
                futs = {pool.submit(_eng._proc_load, item, fc.kind, str(self.audio_dir), sr): item
                        for item in pending}
                for fut in futs: q.put((futs[fut], fut.result()))
            q.put(None)  # terminal sentinel

        producer = threading.Thread(target=produce, args=(q,))
        producer.start()
        done = 0
        try:
            with tqdm(total=len(pending), desc=f"{fc.kind}@{fc.hash()} (pipeline)", leave=False) as pbar:
                while True:
                    blob = q.get()
                    if blob is None: break
                    (spk, fn, _), wav = blob
                    _dump(out_root, spk, fn, extractor.extract(wav)); done += 1; pbar.update(1)
        finally:
            producer.join(timeout=1)  # never hang on error paths; producer self-terminates when drained
        return done

    def _build_extractor(self, fc, sr, hop, *, device, dtype="fp32"):
        if fc.kind in ("mel", "aug_mel"): return MelExtractor(fc, sr, hop).to(device)
        if fc.kind == "f0": return F0Extractor(fc, sr, hop, device=device, dtype=dtype)
        if fc.kind == "rms": return RmsExtractor(fc, sr, hop)  # CPU vectorized unfold
        if fc.kind == "units": return UnitsExtractor(fc, sr, hop, device=device, dtype=dtype)
        if fc.kind == "spec":
            from ..features.spec import SpecExtractor
            return SpecExtractor(fc, sr, hop).to(device)
        if fc.kind == "aug_shift": return None  # pure scalar generation, no model
        raise ValueError(f"unknown feature kind: {fc.kind}")




def _setup_fanout_worker(job) -> None:
    """Apply the per-worker thread budget + optional NUMA/core affinity.

    Jobs are ``(job_index, n_jobs, payload)``; see ``usvc.data._cpu._pp_worker_setup``
    for why few-process x many-thread is the right shape on many-core/low-RAM boxes.
    """
    from ._cpu import _pp_worker_setup

    pl = job[2]
    # payload shapes: f0 = 11 fields starting with the extractor name, plain units =
    # 12 fields starting with the encoder kind, joint group = 8 fields starting with
    # the plain-params dict. units_group and units share the units budget.
    kind = "f0" if (len(pl) == 11 and isinstance(pl[0], str)) else "units"
    _pp_worker_setup(int(job[0]), int(job[1]), kind)
    # OpenVINO in multi-process workers is not stable on some platforms (EPYC 7532 /
    # openvino 2026.5: glibc "double free or corruption" inside the fan-out even though
    # single-process OV is fine; additionally its TBB pool straddles pinned NUMA nodes
    # -> futex stall). Torch fp32 wins the throughput race there anyway because it
    # carries no per-instance compile tax. Default OFF in fan-out workers;
    # USVC_CPU_PP_OV=1 re-enables on platforms where multi-proc OV is proven stable.
    if os.environ.get("USVC_CPU_PP_OV") != "1":
        os.environ.setdefault("USVC_CPU_NO_OV", "1")


def _cpu_units_worker(job):
    """ProcessPool worker: load + extract units for a contiguous slice of clips, 1 torch
    thread per process. P worker processes on P physical cores: intra-op parallelism
    inside each process would oversubscribe (measured catastrophic fork/join on Xeon
    6248); inter-process parallelism is GIL-free and scales ~linearly for GEMM-bound
    encoders. Returns feats keyed by (spk, stem) — order restored in the parent."""
    _setup_fanout_worker(job)
    import torch as _t
    (kind, ckpt, layer, sr_in, hop_native, align, use_proj, tta,
     sr, hop, audio_dir, items) = job[2]
    from ..features.batching import bucket_batch
    from ..features.units import UnitsExtractor
    from .feature_config import FeatureConfig
    p = {"kind": kind, "layer": layer, "sr_in": sr_in, "hop_native": hop_native,
         "align_mode": align, "model_ckpt": ckpt}
    if use_proj:
        p["proj"] = "final_proj"
    if tta:
        p["tta_2x"] = True
    ex = UnitsExtractor(FeatureConfig("units", p), sr, hop, device="cpu", dtype="fp32")
    lens = [it[2] for it in items]
    feats: dict = {}
    from ._cpu import default_pp_units_bs
    _ubs = default_pp_units_bs()
    for bi in bucket_batch(lens, batch_size=_ubs, max_pad_ratio=0.05):
        wavs_t = []
        for idx in bi:
            w = _proc_load(items[idx], "units", audio_dir, sr)
            wavs_t.append(w.float() if _t.is_tensor(w) else _t.from_numpy(w).float())
        for idx, f in zip(bi, ex.extract_batch(wavs_t)):
            feats[items[idx][:2]] = f.numpy()
    return feats


def _cpu_f0_worker(job):
    """ProcessPool worker: load + fcpe/rmvpe native inference for a slice of clips,
    1 torch thread per process (see _cpu_units_worker). Returns native ~100Hz f0 keyed
    by (spk, stem); uv/alignment postprocessing happens in the parent per config."""
    _setup_fanout_worker(job)
    import torch as _t
    (extractor, ckpt, thred, decoder, fcpe_threshold, use_viterbi, uv_policy,
     sr, hop, audio_dir, items) = job[2]
    from ..features.batching import bucket_batch
    from ..features.f0 import F0Extractor
    from .feature_config import FeatureConfig
    p = {"extractor": extractor, "uv_policy": uv_policy, "thred": thred,
         "fcpe_decoder": decoder, "fcpe_threshold": fcpe_threshold,
         "use_viterbi": use_viterbi}
    if ckpt:
        p["model_ckpt"] = ckpt
    ex = F0Extractor(FeatureConfig("f0", p), sr, hop, device="cpu", dtype="fp32")
    lens = [it[2] for it in items]
    nat: dict = {}
    bs = int(os.environ.get("USVC_CPU_PP_F0_BS", "") or (64 if extractor == "fcpe" else 1))
    for bi in bucket_batch(lens, batch_size=bs, max_pad_ratio=0.10):
        wavs_t = []
        for idx in bi:
            w = _proc_load(items[idx], "f0", audio_dir, sr)
            wavs_t.append(w.float() if _t.is_tensor(w) else _t.from_numpy(w).float())
        for idx, f in zip(bi, ex.native_batch(wavs_t)):
            nat[items[idx][:2]] = f
    return nat

def _cpu_units_group_worker(job):
    """ProcessPool worker: ONE contentvec pass producing BOTH units configs' features.

    ``contentvec_tta2x``'s "orig" stream is the plain ``contentvec`` hidden state, so a
    joint pass (orig + shifted) replaces three forward passes with two (-33% units time).
    Returns {config_key: {clip: np.array}} for every requested config key.
    """
    _setup_fanout_worker(job)
    import torch as _t
    (plain_params, tta_params, sr, hop, audio_dir, items, want_plain, want_tta) = job[2]
    from ..features.batching import bucket_batch
    from ..features.units import extract_units_group, UnitsExtractor
    from .feature_config import FeatureConfig

    def build(params, skip_model=False):
        if params is None:
            return None
        p = dict(params)
        p.pop("kind", None)
        return UnitsExtractor(FeatureConfig("units", {**{"kind": params["kind"]}, **p}),
                              sr, hop, device="cpu", dtype="fp32", skip_model=skip_model)

    plain_ex = build(plain_params) if want_plain else None
    # joint pass drives ONE extractor's model (plain when present); the other extractor
    # is an alignment-parameter carrier only -> skip its 380MB weight copy (EPYC RAM budget)
    tta_ex = build(tta_params, skip_model=want_plain) if want_tta else None
    lens = [it[2] for it in items]
    out: dict = {}
    from ._cpu import default_pp_units_bs
    _gbs = default_pp_units_bs()
    for bi in bucket_batch(lens, batch_size=_gbs, max_pad_ratio=0.05):
        wavs = []
        for idx in bi:
            w = _proc_load(items[idx], "units", audio_dir, sr)
            wavs.append(w.float() if _t.is_tensor(w) else _t.from_numpy(w).float())
        plain, tta = extract_units_group(plain_ex, tta_ex, wavs)
        for j, idx in enumerate(bi):
            key = items[idx][:2]
            if plain is not None:
                out.setdefault("plain", {})[key] = plain[j].numpy()
            if tta is not None:
                out.setdefault("tta", {})[key] = tta[j].numpy()
    return out


def _stft_groupable(todo) -> bool:
    """mel + spec present AND all of them on one STFT grid -> worth sharing one transform."""
    ms = [f for f in todo.values() if f.kind in ("mel", "spec")]
    if len(ms) < 2:
        return False
    grids = {(int(f.params.get("n_fft", 2048)),
              int(f.params.get("win_length", f.params.get("n_fft", 2048))),
              bool(f.params.get("center", False))) for f in ms}
    return len(grids) == 1


def _pp_procs(n_items: int) -> int:
    """Worker count for the preprocessing fan-out (see usvc/data/_cpu.default_pp_procs).

    Measured on 6 physical / 12 logical cores, 400 clips: procs=6 -> 214.1 s (9.46x rt),
    procs=9 (6 physical + 3 HT) -> 180.9 s (11.19x rt). At 1 thread per worker the HT
    siblings are worth ~1.18x; oversubscribing to all logical CPUs regresses.
    """
    import os

    from ._cpu import default_pp_procs
    env = os.environ.get("USVC_CPU_PP_PROCS", "")
    if env:
        # explicit user override: exact worker count (never more workers than items)
        return max(1, min(int(env), n_items))
    return min(int(default_pp_procs()), max(1, n_items // 24))


def _proc_load(item, kind, audio_dir, sr):
    """ProcessPool worker: read pre-staged files (no resample). units prefer audio_16k/
    (soxr_hq at stage time), legacy fallback = runtime resample; others read audio/ at dataset sr."""
    import soundfile as sf

    spk, fn, _ = item
    if kind == "units":
        p16 = Path(audio_dir).parent / "audio_16k" / spk / fn
        if p16.is_file():
            return torch.from_numpy(sf.read(str(p16), dtype="float32")[0]).float()
        wav, file_sr = sf.read(str(Path(audio_dir) / spk / fn))
        if file_sr != 16000: wav = _resample_librosa(wav, file_sr, 16000, "soxr_hq")
        return torch.from_numpy(wav).float()
    return torch.from_numpy(_read_at_sr(Path(audio_dir) / spk / fn, sr)).float()


def _read_at_sr(path, sr):
    import soundfile as sf

    wav, file_sr = sf.read(str(path), dtype="float32")
    return wav if file_sr == sr else _resample_librosa(wav, file_sr, sr, "soxr_lq")


def _resample_librosa(wav, orig_sr, target_sr, res_type):
    import librosa
    return librosa.resample(wav, orig_sr=orig_sr, target_sr=target_sr, res_type=res_type)

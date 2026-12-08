"""MLX preprocessing benchmark: naive baseline vs the packed/optimized engine.

Corpora live on the 2T HDD (``/Volumes/2T/usvc_work``); nothing here writes to
the system disk.

    python benchmarks/bench_mlx_preprocess.py baseline  --ds mlx_base  --n 1500
    python benchmarks/bench_mlx_preprocess.py optimized --ds mlx_opt   --n 1500 --dtype fp32
    python benchmarks/bench_mlx_preprocess.py verify    --ds mlx_opt   --n 1500

``baseline`` reproduces *what the repo currently does* with MLX on this box:
``MlxFeatureExtractor`` per clip (units+f0+rms; torch mel/spec), fp32, no
batching, no mx.compile, and 5 per-clip ``.pt`` files written to the HDD.
``optimized`` is ``usvc/data/mlx_engine.py``: packed container, units+f0 only,
bucketed batching + mx.compile, 4-stage pipeline over processes/GPU/threads.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("USVC_MLX_WORK", "/Volumes/2T/usvc_work"))
CORPUS = WORK / "data" / "M4Singer" / "flac"
DATA = WORK / "data" / "mlx_ds"
RESULTS = REPO / "benchmarks" / "results" / "mlx_v2"
sys.path.insert(0, str(REPO))

os.environ.setdefault("USVC_PRETRAINED_DIR", str(WORK / "pretrained"))
os.environ.setdefault("HF_HOME", str(WORK / "cache" / "hf"))


def _busy_bytes_files(path: Path):
    n = 0
    tot = 0
    for p in path.rglob("*"):
        if p.is_file():
            n += 1
            tot += p.stat().st_size
    return n, tot


def _subset_files(n: int) -> list[Path]:
    files = sorted(p for p in CORPUS.glob("*.flac"))
    if not files:
        raise SystemExit(f"no corpus at {CORPUS}")
    if n and n < len(files):
        step = len(files) / n
        files = [files[int(i * step)] for i in range(n)]
    return files


# ---------------------------------------------------------------- baseline

def run_baseline(args) -> dict:
    import mlx.core as mx
    import torch

    from usvc.data.meta import AudioEntry, init_dataset_meta, save_meta
    from usvc.features.mel import MelExtractor, default_mel_config
    from usvc.features.pack_codec import encode_tensor  # noqa: F401 (documented codec contract)
    from usvc.features.rms import RmsExtractor
    from usvc.features.spec import SpecExtractor
    from usvc.data.feature_config import FeatureConfig
    from usvc.hub import ensure_pretrained
    from usvc.io.audio import frame_len_for
    from usvc.nn.mlx.features import MlxFeatureExtractor

    ds = args.ds
    if ds.exists() and args.fresh:
        shutil.rmtree(ds)
    files = _subset_files(args.n)

    import soundfile as sf
    meta = init_dataset_meta(ds, sr=args.sr, hop=args.hop, f0_min=65.0, f0_max=800.0)
    meta.speakers = ["_root"]
    meta.audios = []
    for p in files:
        info = sf.info(p)
        n = int(round(info.frames * args.sr / info.samplerate))
        meta.audios.append(AudioEntry(speaker="_root", file_name=p.stem + ".wav",
                                      frame_len=frame_len_for(n, args.hop),
                                      duration=n / args.sr, audio_samples=n))
    save_meta(meta)
    audio_h = sum(a.duration for a in meta.audios) / 3600.0

    mel_fc = FeatureConfig("mel", default_mel_config())
    spec_fc = FeatureConfig("spec", {"n_fft": 2048, "win_length": 2048, "center": False})
    rms_fc = FeatureConfig("rms", {"win_length": 2048})
    mel_ex = MelExtractor(mel_fc, args.sr, args.hop)
    spec_ex = SpecExtractor(spec_fc, args.sr, args.hop)
    rms_ex = RmsExtractor(rms_fc, args.sr, args.hop)
    mlx_fe = MlxFeatureExtractor(
        sr=args.sr, hop=args.hop,
        units_ckpt=ensure_pretrained("contentvec/pytorch_model.bin"),
        rmvpe_ckpt=ensure_pretrained("rmvpe/model.pt"),
        fcpe_ckpt=ensure_pretrained("fcpe/fcpe.pt"),
        rms_win_length=2048, uv_policy="raw", units_layer=12)
    f0_tag = args.f0 if args.f0 in ("fcpe", "rmvpe") else "fcpe"

    out = {k: ds / k / "h" for k in ("units", "f0", "mel", "spec", "rms")}
    for d in out.values():
        d.mkdir(parents=True, exist_ok=True)

    # warm the graph once (shape-stable work still costs a first-call compile in MLX)
    wav0, _ = sf.read(files[0], dtype="float32")
    mlx_fe.extract(wav=wav0.astype(np.float32), f0_method=f0_tag)
    mx.eval(mx.array(0.0))

    t0 = time.perf_counter()
    bytes_written = 0
    nfiles = 0
    for p in files:
        wav, orig = sf.read(p, dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        wav = wav.astype(np.float32)
        if orig != args.sr:
            import librosa
            wav = librosa.resample(wav, orig_sr=orig, target_sr=args.sr, res_type="soxr_lq").astype(np.float32)
        feats = mlx_fe.extract(wav=wav, f0_method=f0_tag)  # units+f0+rms, MLX GPU per clip
        unit = torch.from_numpy(np.asarray(feats["units"], dtype=np.float32))
        T = unit.shape[0]
        f0 = torch.from_numpy(np.asarray(feats["f0"][:T], dtype=np.float32))
        rms = torch.from_numpy(np.asarray(feats["rms"][:T], dtype=np.float32))
        wavt = torch.from_numpy(np.ascontiguousarray(wav))
        mel = mel_ex.extract(wavt)[:T]
        spec = spec_ex.extract(wavt)[:T]
        for kind, tensor in (("units", unit), ("f0", f0), ("mel", mel),
                             ("spec", spec), ("rms", rms)):
            path = out[kind] / f"{p.stem}.pt"
            torch.save(tensor.contiguous(), path)
            bytes_written += path.stat().st_size
            nfiles += 1
    wall = time.perf_counter() - t0

    rec = {
        "mode": "baseline", "dtype": "fp32", "f0": f0_tag,
        "clips": len(files), "audio_h": audio_h, "wall_s": wall,
        "x_realtime": audio_h * 3600.0 / wall,
        "s_per_audio_h": wall / audio_h,
        "disk_bytes": bytes_written, "gb_per_audio_h": bytes_written / max(audio_h, 1e-9) / 2**30,
        "files_written": nfiles,
    }
    return rec


# ---------------------------------------------------------------- optimized

def run_optimized(args) -> dict:
    import mlx.core as mx

    from usvc.data.meta import init_dataset_meta, save_meta, load_meta
    from usvc.data.mlx_engine import MlxPreprocessEngine

    ds = args.ds
    if ds.exists() and args.fresh:
        shutil.rmtree(ds)
    ds.mkdir(parents=True, exist_ok=True)
    if not (ds / "meta.json").is_file():
        from usvc.data.meta import init_dataset_meta, save_meta
        save_meta(init_dataset_meta(ds, sr=args.sr, hop=args.hop,
                                    f0_min=65.0, f0_max=800.0))

    eng = MlxPreprocessEngine(
        ds, device="gpu", dtype=args.dtype, f0_method=args.f0,
        f0_policies=tuple(args.uv_policy), units_batch=args.units_batch,
        f0_batch=args.f0_batch, units_pad_ratio=args.units_pad_ratio,
        f0_pad_ratio=args.f0_pad_ratio, compile=not args.no_compile,
        decode_workers=args.decode_workers, encode_workers=args.encode_workers)

    # ---- stage (audio into the container). Measured separately: it is a
    # one-time corpus ingest, not part of the per-corpus preprocess loop.
    t_stage = time.perf_counter()
    meta = eng.stage(CORPUS, subset=args.n)
    eng.stage_audio_into_pack()
    stage_wall = time.perf_counter() - t_stage
    audio_h = sum(a.duration for a in meta.audios) / 3600.0

    pack_after_stage = (ds / "pack.bin").stat().st_size
    t0 = time.perf_counter()
    stats = eng.run(features=("f0", "units"), force=False, progress=args.progress)
    wall = time.perf_counter() - t0
    feat_bytes = (ds / "pack.bin").stat().st_size - pack_after_stage

    rec = {
        "mode": "optimized", "dtype": args.dtype, "f0": args.f0,
        "compile": not args.no_compile,
        "units_batch": args.units_batch, "f0_batch": args.f0_batch,
        "clips": stats.get("clips", len(files_guard(meta))),
        "audio_h": audio_h, "wall_s": wall,
        "x_realtime": audio_h * 3600.0 / wall,
        "s_per_audio_h": wall / audio_h,
        "stage_wall_s": stage_wall, "stage_x_realtime": audio_h * 3600.0 / stage_wall,
        "features_bytes": feat_bytes,
        "stage_bytes": pack_after_stage,
        "gb_per_audio_h": feat_bytes / max(audio_h, 1e-9) / 2**30,
        "stage_gb_per_audio_h": pack_after_stage / max(audio_h, 1e-9) / 2**30,
        "files_written": 3,
        "stored_features": ["units", "f0"],
    }
    return rec


def files_guard(meta):
    return meta.audios


# ---------------------------------------------------------------- verify

def run_verify(args) -> dict:
    """Quality gates.

    G1 units fidelity: packed units (fp16 storage decode) vs a *fresh fp32
       unbatched single-clip* MLX reference: cosine + relerr.
    G2 f0 fidelity: voiced RMSE (Hz) + unvoiced-frame mismatch rate vs the same
       reference.
    G3 no-store-equals-recompute: mel/spec/rms recomputed from the *packed*
       audio must equal the extractors' output on the original source wav
       (proves dropping them from disk is lossless for training).
    """
    import mlx.core as mx
    import torch

    from usvc.data.feature_config import FeatureConfig
    from usvc.data.meta import load_meta
    from usvc.features.mel import MelExtractor, default_mel_config
    from usvc.features.rms import RmsExtractor
    from usvc.features.spec import SpecExtractor
    from usvc.hub import ensure_pretrained
    from usvc.io.pack import PackReader
    from usvc.nn.mlx.contentvec import contentvec_from_hf_ckpt
    from usvc.nn.mlx.fcpe import FCPE

    ds = args.ds
    meta = load_meta(ds)
    reader = PackReader(ds, cache_entries=32)
    files = _subset_files(args.n)

    cvec = contentvec_from_hf_ckpt(str(ensure_pretrained("contentvec/pytorch_model.bin")))
    fcpe = FCPE.from_ckpt(str(ensure_pretrained("fcpe/fcpe.pt")))

    audio_tag = f"audio{meta.sr // 1000}k/flac"
    un_tag = next(t for t in _tags(reader) if t.startswith("units/"))
    f0_tag = next(t for t in _tags(reader) if t.startswith("f0/"))

    mel_fc = FeatureConfig("mel", default_mel_config())
    spec_fc = FeatureConfig("spec", {"n_fft": 2048, "win_length": 2048, "center": False})
    rms_fc = FeatureConfig("rms", {"win_length": 2048})
    mel_ex = MelExtractor(mel_fc, meta.sr, meta.hop)
    spec_ex = SpecExtractor(spec_fc, meta.sr, meta.hop)
    rms_ex = RmsExtractor(rms_fc, meta.sr, meta.hop)

    cos, relerr, f0_rmse, uv_mis = [], [], [], []
    mel_rel, spec_rel, rms_rel = [], [], []
    import soundfile as sf
    for p in files:
        stem = p.stem
        spk = "_root"
        if not reader.exists(un_tag, spk, stem):
            continue
        packed_units = reader.read(un_tag, spk, stem).numpy().astype(np.float32)
        packed_f0 = reader.read(f0_tag, spk, stem).numpy().astype(np.float32)

        # reference: fresh fp32, single clip, unbatched, straight from source
        wav, orig = sf.read(p, dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        wav = wav.astype(np.float32)
        if orig != 16000:
            import librosa
            wav16 = librosa.resample(wav, orig_sr=orig, target_sr=16000, res_type="soxr_hq").astype(np.float32)
        else:
            wav16 = wav
        hidden = cvec.encode(mx.array(wav16)[None, :, None], layer=12)
        mx.eval(hidden)
        hid = np.array(hidden.astype(mx.float32))[0]
        n_target = packed_units.shape[0]
        ratio = (meta.hop / meta.sr) / (320.0 / 16000.0)
        idx = np.clip(np.floor(ratio * np.arange(n_target)).astype(np.int64), 0, hid.shape[0] - 1)
        ref_units = hid[idx]
        a, b = packed_units.reshape(-1), ref_units.reshape(-1)
        cos.append(float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)))
        relerr.append(float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12)))

        # reference f0 from the *dataset-sr* wav (same input the baseline used)
        wavsr, osr = sf.read(p, dtype="float32")
        if wavsr.ndim > 1:
            wavsr = wavsr.mean(axis=1)
        if osr != meta.sr:
            import librosa
            wavsr = librosa.resample(wavsr, orig_sr=osr, target_sr=meta.sr, res_type="soxr_lq").astype(np.float32)
        f0_nat = np.asarray(fcpe.infer_from_audio(mx.array(wavsr.astype(np.float32)), sample_rate=meta.sr),
                            dtype=np.float32)
        t0 = np.arange(len(f0_nat), dtype=np.float32) / 100.0
        tt = (meta.hop / meta.sr) * np.arange(packed_f0.shape[0], dtype=np.float32)
        ref_f0 = np.interp(tt, t0, f0_nat).astype(np.float32)
        both = (ref_f0 > 0) & (packed_f0 > 0)
        uv_mis.append(float(np.mean((ref_f0 > 0) != (packed_f0 > 0))))
        if both.sum():
            f0_rmse.append(float(np.sqrt(np.mean((packed_f0[both] - ref_f0[both]) ** 2))))

        # G3: recompute dropped features from the PACKED audio vs source-extracted
        audio_stem = stem + ".wav"  # audio blocks key by the staging file name
        if reader.exists(audio_tag, spk, audio_stem):
            pw = reader.read(audio_tag, spk, audio_stem).numpy()
            t_src = torch.from_numpy(np.ascontiguousarray(wavsr))
            t_pack = torch.from_numpy(np.ascontiguousarray(pw))
            mel_rel.append(float(np.abs(mel_ex.extract(t_pack) - mel_ex.extract(t_src)).max()))
            spec_rel.append(float(np.abs(spec_ex.extract(t_pack) - spec_ex.extract(t_src)).max()))
            rms_rel.append(float(np.abs(rms_ex.extract(t_pack) - rms_ex.extract(t_src)).max()))
        if len(cos) >= args.limit:
            break

    return {
        "clips": len(cos),
        "units_cosine_min": min(cos), "units_cosine_mean": float(np.mean(cos)),
        "units_relerr_mean": float(np.mean(relerr)),
        "f0_rmse_hz_mean": float(np.mean(f0_rmse)) if f0_rmse else None,
        "f0_uv_mismatch_mean": float(np.mean(uv_mis)),
        "recompute_mel_max_abs": max(mel_rel) if mel_rel else None,
        "recompute_spec_max_abs": max(spec_rel) if spec_rel else None,
        "recompute_rms_max_abs": max(rms_rel) if rms_rel else None,
    }


def _tags(reader):
    return [r[0] for r in reader.idx.execute("SELECT DISTINCT feature FROM blocks")]


# ---------------------------------------------------------------- main

def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["baseline", "optimized", "verify"])
    ap.add_argument("--ds", default=None)
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--sr", type=int, default=44100)
    ap.add_argument("--hop", type=int, default=512)
    ap.add_argument("--dtype", default="fp32", choices=["fp32", "fp16", "bf16"])
    ap.add_argument("--f0", default="fcpe", choices=["fcpe", "rmvpe"])
    ap.add_argument("--units-batch", type=int, default=8)
    ap.add_argument("--f0-batch", type=int, default=32)
    ap.add_argument("--units-pad-ratio", type=float, default=0.0)
    ap.add_argument("--f0-pad-ratio", type=float, default=0.10)
    ap.add_argument("--uv-policy", nargs="+", default=["raw"])
    ap.add_argument("--decode-workers", type=int, default=None)
    ap.add_argument("--encode-workers", type=int, default=3)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--progress", action="store_true")
    ap.add_argument("--limit", type=int, default=60)
    ap.add_argument("--tag", default=None)
    a = ap.parse_args(argv)

    if a.ds is None:
        a.ds = DATA / {"baseline": "mlx_base", "optimized": "mlx_opt",
                       "verify": "mlx_opt"}[a.cmd]
    a.ds = Path(a.ds)
    if not a.ds.is_absolute():
        a.ds = DATA / a.ds

    rec = {"baseline": run_baseline, "optimized": run_optimized,
           "verify": run_verify}[a.cmd](a)
    RESULTS.mkdir(parents=True, exist_ok=True)
    tag = a.tag or f"{a.cmd}_{a.dtype}_{a.f0}_n{a.n}"
    out = RESULTS / f"{tag}.json"
    out.write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1))
    print(f"\n-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

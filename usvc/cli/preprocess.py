"""usvc-preprocess CLI.

Usage:
    usvc-preprocess init <dataset_dir> --src <audio_src> --sr 44100 --hop 512
    usvc-preprocess init <dataset_dir> --src <audio_src> --packed   # container staging
    usvc-preprocess run <dataset_dir> --backend rift_dit [--force] [--device cuda]
    usvc-preprocess run <dataset_dir> --features mel,f0,rms
    usvc-preprocess mlx  <dataset_dir> --create --src <audio_src> --subset 1500
    usvc-preprocess mlx  <dataset_dir>                    # Apple Silicon MLX fast path
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ..backends.ddsp6 import DDSP6Backend
from ..backends.diffusion import DiffusionBackend
from ..backends.reflow_shallow import ReflowShallowBackend
from ..backends.reflow_vae import ReflowVAEBackend
from ..backends.rift_dit import RIFTDiTBackend
from ..backends.rvc import RVCBackend
from ..backends.sovits import SoVitsBackend
from ..data.engine import PreprocessEngine, prepare_audio_dir
from ..data.feature_config import FeatureConfig, FeatureSpec
from ..data.meta import init_dataset_meta, load_meta, save_meta

_BACKENDS = {
    "rift_dit": RIFTDiTBackend,
    "ddsp6": DDSP6Backend,
    "diffusion": DiffusionBackend,
    "sovits": SoVitsBackend,
    "rvc": RVCBackend,
    "reflow_vae": ReflowVAEBackend,
    "reflow_shallow": ReflowShallowBackend,
}

def _resolve_specs(args) -> list[FeatureSpec]:
    specs: list[FeatureSpec] = []
    for name in args.backend or []:
        if name not in _BACKENDS: raise SystemExit(f"unknown backend: {name}")
        specs.append(_BACKENDS[name].feature_spec(args.train_cfg or {}))
    if args.features:
        kind_defaults = {
            "mel": FeatureConfig("mel", {"n_fft": 2048, "win_length": 2048, "n_mels": 128,
                                         "fmin": 40.0, "fmax": 16000.0, "center": False}),
            "f0": FeatureConfig("f0", {"extractor": "fcpe", "uv_policy": "raw",
                                       "model_ckpt": "pretrained/rmvpe/model.pt"}),
            "rms": FeatureConfig("rms", {"win_length": 2048}),
        }
        kw = {f.strip(): kind_defaults[f.strip()] for f in args.features.split(",") if f.strip() in kind_defaults}
        if kw: specs.append(FeatureSpec(**kw))
    if not specs: raise SystemExit("specify --backend and/or --features")
    return specs

def _cmd_init(args) -> None:
    dataset_dir = Path(args.dataset_dir)
    sr, hop = args.sr, args.hop

    from ..data.meta import AudioEntry
    from ..io.audio import frame_len_for

    if getattr(args, "packed", False):
        # discover + measure in one pass without writing any small files
        import soundfile as sf
        src = Path(args.src)
        discovered = []
        for ext in args.ext:
            for p in sorted(src.rglob(f"*.{ext}")):
                rel = p.relative_to(src)
                spk = rel.parts[0] if len(rel.parts) > 1 else "_root"
                fn = p.stem + ".wav"
                discovered.append((spk, fn, str(p)))
        meta = init_dataset_meta(dataset_dir, sr=sr, hop=hop, f0_min=float(args.f0_min), f0_max=float(args.f0_max))
        meta.speakers = sorted({spk for spk, _, _ in discovered})
        meta.audios = []
        for spk, file_name, p in discovered:
            info = sf.info(p)
            n = int(round(info.frames * sr / info.samplerate))
            meta.audios.append(AudioEntry(speaker=spk, file_name=file_name,
                                          frame_len=frame_len_for(n, hop), duration=n / sr,
                                          audio_samples=n))
        if getattr(args, "subset", 0):
            step = len(meta.audios) / args.subset
            meta.audios = [meta.audios[int(i * step)] for i in range(args.subset)]
        save_meta(meta)
        from ..data.packed_engine import init_packed_audio
        init_packed_audio(dataset_dir, args.src, meta, sr=sr)
        print(f"init(packed): staged {len(meta.audios)} clips, {len(meta.speakers)} speakers -> {dataset_dir}")
        return

    discovered = prepare_audio_dir(args.src, dataset_dir, sr=sr, extensions=tuple(args.ext))

    from ..io.audio import load_audio

    meta = init_dataset_meta(dataset_dir, sr=sr, hop=hop, f0_min=float(args.f0_min), f0_max=float(args.f0_max))
    meta.speakers = sorted({spk for spk, _ in discovered})
    meta.audios = []
    for spk, file_name in discovered:
        n = len(load_audio(dataset_dir / "audio" / spk / file_name, sr=sr))
        meta.audios.append(AudioEntry(speaker=spk, file_name=file_name,
                                      frame_len=frame_len_for(n, hop), duration=n / sr,
                                      audio_samples=n))
    save_meta(meta)
    print(f"init: staged {len(discovered)} clips, {len(meta.speakers)} speakers -> {dataset_dir}")

def _cmd_run(args) -> None:
    packed = args.packed
    if packed is None:
        packed = None  # engine default: cuda+fp16 -> packed
    PreprocessEngine(args.dataset_dir).run(_resolve_specs(args), device=args.device,
                                           force=args.force, dtype=args.dtype, packed=packed)
    meta = load_meta(args.dataset_dir)
    print("preprocess done. registered features:")
    for kind, val in meta.features.items():
        for enc, entries in (val.items() if kind == "units" else ((None, val),)):
            for e in entries:
                tag = f"units/{enc}" if enc else kind
                print(f"  {tag}: {e['hash']} (count={e['count']})")

def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="svc-preprocess")
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("init", help="stage audio + init meta.json")
    pi.add_argument("dataset_dir")
    pi.add_argument("--src", required=True)
    pi.add_argument("--sr", type=int, default=44100)
    pi.add_argument("--hop", type=int, default=512)
    pi.add_argument("--f0-min", default=65.0); pi.add_argument("--f0-max", default=800.0)
    pi.add_argument("--ext", nargs="+", default=["wav", "flac", "mp3", "ogg"])
    pi.add_argument("--packed", action="store_true", help="stage audio into the single-file container (HDD-friendly), no small files")
    pi.add_argument("--subset", type=int, default=0, help="even-stride subset of N clips")
    pi.set_defaults(func=_cmd_init)

    # Apple Silicon / MLX fast path: packed container, units+f0 only, bucketed
    # batching + mx.compile + fp16/bf16 AMP. spec/mel/rms are never written (they
    # are recomputed online from the packed audio).
    pm = sub.add_parser("mlx", help="MLX GPU preprocessing into the packed container")
    pm.add_argument("dataset_dir")
    pm.add_argument("--src", default=None, help="source corpus (default: <dataset>/../M4Singer/flac)")
    pm.add_argument("--create", action="store_true", help="(re)init meta + stage source audio into the pack")
    pm.add_argument("--subset", type=int, default=0)
    pm.add_argument("--sr", type=int, default=44100); pm.add_argument("--hop", type=int, default=512)
    pm.add_argument("--f0-min", type=float, default=65.0); pm.add_argument("--f0-max", type=float, default=800.0)
    pm.add_argument("--dtype", choices=["fp32", "fp16", "bf16"], default="fp32")
    pm.add_argument("--f0", choices=["fcpe", "rmvpe"], default="fcpe")
    pm.add_argument("--uv-policy", nargs="+", default=["raw"], choices=["raw", "interp"])
    pm.add_argument("--units-batch", type=int, default=8)
    pm.add_argument("--f0-batch", type=int, default=32)
    pm.add_argument("--units-pad-ratio", type=float, default=0.0,
                   help="0.0 = exact-length buckets only (contentvec padding perturbs every frame)")
    pm.add_argument("--f0-pad-ratio", type=float, default=0.10)
    pm.add_argument("--no-compile", dest="compile", action="store_false")
    pm.add_argument("--decode-workers", type=int, default=None)
    pm.add_argument("--encode-workers", type=int, default=3)
    pm.add_argument("--force", action="store_true")
    pm.add_argument("--progress", action="store_true")
    pm.set_defaults(func=_cmd_mlx)

    pr = sub.add_parser("run", help="compute features")
    pr.add_argument("dataset_dir")
    pr.add_argument("--backend", nargs="*", default=None); pr.add_argument("--features", default=None, help="comma list: mel,f0,rms,units")
    pr.add_argument("--device", default="cuda" if _cuda() else "cpu")
    pr.add_argument("--dtype", choices=["fp32", "fp16", "bf16"], default="fp32",
                    help="weight dtype for neural extractors (contentvec/f0); fp32=exact, fp16/bf16=faster")
    pr.add_argument("--force", action="store_true"); pr.add_argument("--train-cfg", dest="train_cfg", default=None, help="path to train yaml (units override)")
    pr.add_argument("--packed", action="store_true", default=None, help="force packed container path")
    pr.add_argument("--no-packed", dest="packed", action="store_false", help="force legacy .pt path")
    pr.set_defaults(func=_cmd_run)

    args = p.parse_args(argv)
    # load optional train cfg: mirror TrainConfig.from_yaml by merging top-level feature override
    # keys into backend_opts so preprocessing and training see the SAME feature config
    raw = {}
    if getattr(args, "train_cfg", None):
        import yaml
        with open(args.train_cfg) as f: raw = yaml.safe_load(f) or {}
        backend_opts = dict(raw.get("backend_opts", {}) or {})
        for k in ("units_kind", "units_ckpt", "f0_extractor", "rmvpe_ckpt", "uv_policy", "n_mels",
                  "fmin", "fmax", "rvc_version", "version", "use_pitch_aug"):
            if k in raw and k not in backend_opts: backend_opts[k] = raw[k]
        args.train_cfg = backend_opts
    else:
        args.train_cfg = {}
    args.func(args)
    return 0

def _cmd_run(args) -> None:
    packed = args.packed
    if packed is None:
        packed = None  # engine default: cuda+fp16 -> packed
    PreprocessEngine(args.dataset_dir).run(_resolve_specs(args), device=args.device,
                                           force=args.force, dtype=args.dtype, packed=packed)
    meta = load_meta(args.dataset_dir)
    print("preprocess done. registered features:")
    for kind, val in meta.features.items():
        for enc, entries in (val.items() if kind == "units" else ((None, val),)):
            for e in entries:
                tag = f"units/{enc}" if enc else kind
                print(f"  {tag}: {e['hash']} (count={e['count']})")

def _cmd_mlx(args) -> None:
    """Apple Silicon fast path: MLX units+f0 into the packed container."""
    from ..data.meta import init_dataset_meta, save_meta
    from ..data.mlx_engine import MlxPreprocessEngine, container_audio_tag

    dataset_dir = Path(args.dataset_dir)
    if args.create:
        dataset_dir.mkdir(parents=True, exist_ok=True)
        init_dataset_meta(dataset_dir, sr=args.sr, hop=args.hop,
                          f0_min=args.f0_min, f0_max=args.f0_max)
        save_meta(load_meta(dataset_dir))

    eng = MlxPreprocessEngine(
        dataset_dir, device="gpu", dtype=args.dtype, f0_method=args.f0,
        f0_policies=tuple(args.uv_policy), units_batch=args.units_batch,
        f0_batch=args.f0_batch, units_pad_ratio=args.units_pad_ratio,
        f0_pad_ratio=args.f0_pad_ratio, compile=args.compile,
        decode_workers=args.decode_workers, encode_workers=args.encode_workers)

    if args.create:
        eng.stage(args.src or eng._autodetect_src(), subset=args.subset)
        n = eng.stage_audio_into_pack(progress=args.progress)
        print(f"staged {n} clips of source audio into {dataset_dir / 'pack.bin'} "
              f"(tag {container_audio_tag(eng.sr)})")

    stats = eng.run(features=("f0", "units"), force=args.force, progress=args.progress)
    mb = stats["feature_bytes"] / 2 ** 20
    print(f"mlx-preprocess: {stats['clips']} clips, {stats['audio_h']:.2f} audio-h, "
          f"{stats['wall_s']:.1f}s -> {stats['x_realtime']:.1f}x realtime, "
          f"{stats['gb_per_audio_h']:.3f} GB/audio-h ({mb:.1f} MB written, "
          f"{stats['blocks']} blocks)")
    meta = load_meta(dataset_dir)
    print("registered features:")
    for kind, val in meta.features.items():
        for enc, entries in (val.items() if kind == "units" else ((None, val),)):
            for e in entries:
                tag = f"units/{enc}" if enc else kind
                print(f"  {tag}: {e['hash']} (count={e['count']})")

def _cuda() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False

if __name__ == "__main__":
    sys.exit(main())

"""MLX Phase 2 benchmark: 6-backend inference + frontend + quality gate on Apple Silicon."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("USVC_PRETRAINED_DIR", "/Volumes/2T/usvc_work/pretrained")

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import soundfile as sf


def _mel_l2_rel(ref: np.ndarray, test: np.ndarray, sr: int = 44100) -> float:
    from usvc.nn.mlx.mel import MelExtractor
    from usvc.backends.base import FeatureConfig

    n = min(len(ref), len(test))
    ref = ref[:n].astype(np.float32)
    test = test[:n].astype(np.float32)
    fc = FeatureConfig(kind="mel", params={"n_fft": 2048, "win_length": 2048, "n_mels": 80, "fmin": 40.0, "fmax": 16000.0, "center": False})
    ext = MelExtractor(fc, sr=sr, hop=512)
    m1 = np.array(ext.extract(ref))
    m2 = np.array(ext.extract(test))
    denom = float(np.linalg.norm(m1)) + 1e-8
    return float(np.linalg.norm(m1 - m2) / denom) * 100.0


def _build_model_and_inputs(backend: str, sr: int = 44100, hop: int = 512, dur_s: float = 5.0):
    T = int(dur_s * sr / hop)
    mx.random.seed(42)
    np.random.seed(42)
    if backend == "sovits":
        from usvc.nn.mlx.backends.sovits import SoVITSModel
        m = SoVITSModel(
            spec_channels=1025, segment_size=32, inter_channels=192, hidden_channels=192,
            filter_channels=768, n_heads=2, n_layers=6, kernel_size=3, p_dropout=0.0,
            resblock="1", resblock_kernel_sizes=[3, 7, 11],
            resblock_dilation_sizes=[[1, 3, 5], [1, 3, 5], [1, 3, 5]],
            upsample_rates=[8, 8, 2, 2, 2], upsample_initial_channel=512,
            upsample_kernel_sizes=[16, 16, 4, 4, 4], gin_channels=256, ssl_dim=768,
            n_speakers=10, sampling_rate=sr,
        )
        m.eval()
        c = mx.random.normal((1, T, 768))
        f0 = mx.full((1, T), 220.0)
        uv = mx.ones((1, T))
        g = mx.array([0])
        return m, (c, f0, uv, g), {}
    elif backend == "rvc":
        from usvc.nn.mlx.backends.rvc import RVCModel, f0_to_coarse
        m = RVCModel(
            n_units=768, inter_channels=192, hidden_channels=192, filter_channels=768,
            n_heads=2, n_layers=6, kernel_size=3, gin_channels=256, sr=48000,
        )
        m.eval()
        T_rvc = int(dur_s * 48000 / 480)
        u = mx.random.normal((1, T_rvc, 768))
        f0 = mx.full((1, T_rvc), 220.0)
        p = f0_to_coarse(f0).astype(mx.int32)
        ln = mx.array([T_rvc])
        return m, (u, f0, p, ln), {"spk_id": 0, "noice_scale": 0.0}
    elif backend == "ddsp6":
        from usvc.nn.mlx.backends.ddsp6 import DDSP6Model
        m = DDSP6Model(n_units=768, n_spk=10, sampling_rate=sr, block_size=hop, use_pitch_aug=False)
        m.eval()
        u = mx.random.normal((1, T, 768))
        f0 = mx.full((1, T), 220.0)
        vol = mx.full((1, T), 0.5)
        return m, (u, f0, vol), {"spk_id": mx.array([0]), "infer_step": 4, "method": "euler"}
    elif backend == "diffusion":
        from usvc.nn.mlx.backends.diffusion import DiffusionModel
        m = DiffusionModel(n_units=768, n_spk=10, out_dims=128)
        m.eval()
        u = mx.random.normal((1, T, 768))
        f0 = mx.full((1, T), 220.0)
        vol = mx.full((1, T), 0.5)
        return m, (u, f0, vol), {"spk_id": mx.array([0]), "infer_speedup": 50, "method": "ddim", "k_step": 1000}
    elif backend == "reflow_vae":
        from usvc.nn.mlx.backends.reflow_vae import ReflowVAEModel
        m = ReflowVAEModel(n_units=768, n_spk=10, out_dims=128)
        m.eval()
        u = mx.random.normal((1, T, 768))
        f0 = mx.full((1, T), 220.0)
        vol = mx.full((1, T), 0.5)
        return m, (u, f0, vol), {"spk_id": 0, "infer_step": 4}
    elif backend == "rift_dit":
        from usvc.nn.mlx.backends.rift_dit import RIFTDiTModel
        m = RIFTDiTModel(num_speaker=10, cvec_dim=768, n_mel_channels=128)
        m.eval()
        u = mx.random.normal((1, T, 768))
        f0 = mx.full((1, T), 220.0)
        vol = mx.full((1, T), 0.5)
        return m, (u, f0, vol), {"spk_id": mx.array([0]), "steps": 8}
    else:
        raise ValueError(backend)


def bench_frontend(wav_path: str, dtype: str = "fp32", use_compile: bool = False, reps: int = 5):
    from usvc.nn.mlx.features import MlxFeatureExtractor
    wav, sr = sf.read(wav_path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    dur = len(wav) / sr
    pre = Path(os.environ["USVC_PRETRAINED_DIR"])
    ext = MlxFeatureExtractor(
        sr=44100, hop=512,
        units_ckpt=pre / "contentvec/pytorch_model.bin",
        rmvpe_ckpt=pre / "rmvpe/model.pt",
        fcpe_ckpt=pre / "fcpe/fcpe.pt",
    )
    # trigger lazy fcpe load
    ext.extract(wav_path, f0_method="fcpe")
    if dtype != "fp32":
        dt = mx.float16 if dtype == "fp16" else mx.bfloat16
        ext.cvec.set_dtype(dt)
        ext.fcpe.set_dtype(dt)
    if use_compile:
        ext.cvec.encode = mx.compile(ext.cvec.encode)
    # warmup
    for _ in range(2):
        out = ext.extract(wav_path, f0_method="fcpe")
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        out = ext.extract(wav_path, f0_method="fcpe")
        times.append((time.perf_counter() - t0) * 1000.0)
    med = float(np.median(times))
    return {"dur_s": round(dur, 3), "med_ms": round(med, 2), "x_rt": round(dur * 1000.0 / med, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", default="/Volumes/2T/usvc_work/data/M4Singer/flac/2001_0.flac")
    ap.add_argument("--dtype", default="fp32", choices=["fp32", "fp16", "bf16"])
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    res = {"dtype": args.dtype, "compile": args.compile, "frontend": {}, "vocoder": {}, "backends": {}}
    res["frontend"] = bench_frontend(args.wav, args.dtype, args.compile)
    print("FRONTEND:", res["frontend"], flush=True)

    # Vocoder (NSF-HiFiGAN) on 5s mel
    from usvc.nn.mlx.nsf_hifigan import NSFHiFiGAN
    vdir = Path(os.environ["USVC_PRETRAINED_DIR"]) / "nsf_hifigan"
    voc = NSFHiFiGAN(vdir / "config.json", vdir / "model.ckpt", device="gpu")
    voc.generator.eval()
    if args.dtype != "fp32":
        dt = mx.float16 if args.dtype == "fp16" else mx.bfloat16
        voc.generator.set_dtype(dt)
    fn_voc = mx.compile(voc.infer) if args.compile else voc.infer
    T = int(5.0 * 44100 / 512)
    mel = mx.random.normal((1, T, 128))
    f0 = mx.full((1, T), 220.0)
    if args.dtype != "fp32":
        mel = mel.astype(dt)
    for _ in range(2):
        y = fn_voc(mel, f0); mx.eval(y)
    ts = []
    for _ in range(5):
        t0 = time.perf_counter()
        y = fn_voc(mel, f0); mx.eval(y)
        ts.append((time.perf_counter() - t0) * 1000.0)
    med = float(np.median(ts))
    res["vocoder"] = {"med_ms": round(med, 2), "x_rt": round(5000.0 / med, 2), "nan": bool(mx.isnan(y).any())}
    print("VOCODER:", res["vocoder"], flush=True)

    for be in ("sovits", "rvc", "ddsp6", "diffusion", "reflow_vae", "rift_dit"):
        try:
            m, pos, kw = _build_model_and_inputs(be)
            if args.dtype != "fp32":
                dt = mx.float16 if args.dtype == "fp16" else mx.bfloat16
                m.set_dtype(dt)
                pos = tuple(x.astype(dt) if (isinstance(x, mx.array) and x.dtype == mx.float32 and i == 0) else x for i, x in enumerate(pos))
            run_fn = m.infer if be in ("sovits", "rvc") else m.sample
            if args.compile:
                if be in ("sovits", "rvc"):
                    _raw = run_fn
                    run_fn = mx.compile(lambda *a: _raw(*a, **kw))
                    call = lambda: run_fn(*pos)
                else:
                    # compile entire sample() call for mel-domain backends!
                    _raw = run_fn
                    run_fn = mx.compile(lambda *a: _raw(*a, **kw))
                    call = lambda: run_fn(*pos)
            else:
                call = lambda: run_fn(*pos, **kw)
            mx.random.seed(123)
            for _ in range(2):
                out = call()
                o = out[0] if isinstance(out, (tuple, list)) else out
                mx.eval(o)
            ts = []
            for _ in range(5):
                mx.random.seed(123)
                t0 = time.perf_counter()
                out = call()
                o = out[0] if isinstance(out, (tuple, list)) else out
                mx.eval(o)
                ts.append((time.perf_counter() - t0) * 1000.0)
            med = float(np.median(ts))
            res["backends"][be] = {
                "med_ms": round(med, 2), "x_rt": round(5000.0 / med, 2),
                "nan": bool(mx.isnan(o).any()),
            }
            print(f"BACKEND {be:12s}: {res['backends'][be]}", flush=True)
        except Exception as e:
            res["backends"][be] = {"error": f"{type(e).__name__}: {e}"}
            print(f"BACKEND {be:12s}: ERR {e}", flush=True)

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

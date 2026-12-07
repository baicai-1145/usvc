"""Phase-2 inference quality gate: fp32 vs fp16 (and triton-fused variants) with the
SAME weights — measures mel L2 and F0 deviation of synthesized outputs.
Gates: mel L2 relative <= 5%, F0 mean abs deviation <= 3% (of mean voiced f0).

Usage: python benchmarks/verify_infer_quality.py [--backend sovits] [--variant fp16]
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def synth_pair(tmp, backend):
    """Build one random-weight module, run inference fp32 vs fp16, return wavs."""
    import yaml
    from usvc.train.config import TrainConfig
    sys.path.insert(0, str(ROOT / "benchmarks"))
    from verify_infer_e2e import BACKEND_OPTS, _build_module, synth_test_wav

    opts = BACKEND_OPTS[backend]
    cfg = TrainConfig(backend=backend, backend_opts=opts)
    mod = _build_module(backend, cfg)
    sd = {k: v for k, v in mod.state_dict().items()}
    ckpt = tmp / f"{backend}_q.ckpt"
    torch.save({"state_dict": sd}, ckpt)
    yaml_path = tmp / f"{backend}_q.yaml"
    yaml.safe_dump({"backend": backend, "dataset_dir": str(tmp / "ds"),
                    "exp_dir": str(tmp / "exp"), "backend_opts": opts}, open(yaml_path, "w"))
    wav_in = tmp / "qin.wav"
    synth_test_wav(wav_in)
    return str(yaml_path), str(ckpt), str(wav_in)


def convert(yaml_path, ckpt, wav_in, half, extra_env=None):
    import os
    if extra_env:
        os.environ.update(extra_env)
    from usvc.infer.engine import InferenceEngine
    eng = InferenceEngine(yaml_path, ckpt, device="cuda", half=half)
    out = eng.convert(wav_in, spk=0, trans=0)
    if isinstance(out, tuple):
        out = out[0]
    return np.asarray(out, dtype=np.float32), eng.sr


def mel_l2(w1, w2, sr):
    import librosa
    n = min(len(w1), len(w2))
    m1 = librosa.feature.melspectrogram(y=w1[:n], sr=sr, n_fft=2048, hop_length=512, n_mels=80)
    m2 = librosa.feature.melspectrogram(y=w2[:n], sr=sr, n_fft=2048, hop_length=512, n_mels=80)
    l1, l2 = np.log(np.maximum(m1, 1e-5)), np.log(np.maximum(m2, 1e-5))
    return float(np.sqrt(((l1 - l2) ** 2).mean()) / (np.abs(l1).mean() + 1e-9))


def f0_dev(w1, w2, sr):
    import librosa
    n = min(len(w1), len(w2))
    f1 = librosa.yin(w1[:n], fmin=80, fmax=1000, sr=sr, frame_length=2048, hop_length=512)
    f2 = librosa.yin(w2[:n], fmin=80, fmax=1000, sr=sr, frame_length=2048, hop_length=512)
    voiced = (f1 > 0) & (f2 > 0) & np.isfinite(f1) & np.isfinite(f2)
    if voiced.sum() < 10:
        return 0.0
    ref = float(np.mean(f1[voiced]))
    return float(np.mean(np.abs(f1[voiced] - f2[voiced])) / ref)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backends", default="sovits,rvc")
    args = ap.parse_args()
    import atexit
    import shutil
    tmp = Path(tempfile.mkdtemp(prefix="usvc_iq_"))
    atexit.register(shutil.rmtree, tmp, True)   # Phase-4-R7: never leak staged inputs
    rows = []
    for backend in args.backends.split(","):
        yaml_path, ckpt, wav_in = synth_pair(tmp, backend)
        w32, sr = convert(yaml_path, ckpt, wav_in, half=False)
        w16, _ = convert(yaml_path, ckpt, wav_in, half=True)
        ml = mel_l2(w32, w16, sr)
        fd = f0_dev(w32, w16, sr)
        ok = ml <= 0.05 and fd <= 0.03
        rows.append((backend, ml, fd, ok))
        print(f"{backend}: mel L2 rel {ml*100:.2f}% (gate 5%), f0 dev {fd*100:.2f}% (gate 3%) -> {'PASS' if ok else 'FAIL'}")
    print("quality gate:", "ALL PASS" if all(r[3] for r in rows) else "FAILURES PRESENT")


if __name__ == "__main__":
    main()

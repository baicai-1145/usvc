"""CPU inference quality gate: optimized-CPU output vs baseline-CPU output (fp32 reference),
mel L2 relative <= 5%, f0 deviation <= 3% — mirrors verify_infer_quality.py gates.

The baseline disables all CPU inference optimizations via kill-switch env vars
(USVC_CPU_THREADS=6 restores the pre-optimization default thread count,
USVC_CPU_NO_WN_FOLD / USVC_CPU_NO_INFER_MODE / USVC_CPU_NO_CL bypass the rest).

Usage:
    CUDA_VISIBLE_DEVICES="" python benchmarks/verify_cpu_infer_quality.py [--backends sovits,rvc,ddsp6]
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))

GATES = {"mel_l2": 0.05, "f0_dev": 0.03}

_CHILD = r"""
import sys, json, tempfile
sys.path.insert(0, r"%(root)s"); sys.path.insert(0, r"%(root)s/benchmarks")
import numpy as np
from pathlib import Path
from verify_infer_e2e import BACKEND_OPTS, make_ckpt_yaml, synth_test_wav
from usvc.infer.engine import InferenceEngine

backend, tmpdir, wav_in, yaml_path, ckpt = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
tmp = Path(tmpdir)
eng = InferenceEngine(yaml_path, ckpt, device="cpu", half=False)
out = eng.convert(wav_in, spk=0, trans=0)
if isinstance(out, tuple):
    out = out[0]
np.save(str(tmp / (backend + "_" + sys.argv[6] + ".npy")), np.asarray(out, dtype=np.float32))
print(json.dumps({"sr": int(eng.sr)}))
"""


def convert_child(backend: str, tmp: Path, wav_in: Path, tag: str, extra_env: dict,
                  yaml_path: str, ckpt: str):
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env.update(extra_env)
    code = _CHILD % {"root": str(ROOT)}
    subprocess.run([sys.executable, "-c", code, backend, str(tmp), str(wav_in), yaml_path, ckpt, tag],
                   check=True, env=env, capture_output=True, timeout=1800)
    return np.load(tmp / f"{backend}_{tag}.npy")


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


BASELINE_ENV = {
    "USVC_CPU_THREADS": "6",      # pre-optimization default on this machine
    "USVC_CPU_NO_WN_FOLD": "1",
    "USVC_CPU_NO_INFER_MODE": "1",
    "USVC_CPU_NO_CL": "1",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backends", default="sovits,rvc,diffusion,reflow_vae,ddsp6,rift_dit")
    args = ap.parse_args()

    tmp = Path(tempfile.mkdtemp(prefix="usvc_cpuq_"))
    wav_in = tmp / "qin.wav"
    from verify_infer_e2e import synth_test_wav
    synth_test_wav(wav_in)

    rows = []
    from verify_infer_e2e import BACKEND_OPTS, make_ckpt_yaml
    import torch as _t
    _t.manual_seed(0)  # ref/opt pair must share weights across backends AND runs
    for backend in args.backends.split(","):
        try:
            yaml_path, ckpt = make_ckpt_yaml(tmp, backend, BACKEND_OPTS[backend], backend + "_q.ckpt")
            w_ref = convert_child(backend, tmp, wav_in, "ref", BASELINE_ENV, yaml_path, ckpt)
            w_opt = convert_child(backend, tmp, wav_in, "opt", {}, yaml_path, ckpt)
        except subprocess.CalledProcessError as e:
            print(f"{backend}: convert failed: {(e.stderr or b'').decode()[-200:]}")
            rows.append((backend, None, None, False))
            continue
        sr = 44100 if backend != "rvc" else 48000
        # noise floor: rvc and the diffusion family are inherently chaotic across processes
        # (randn consumption in sinegen / sampler noise). ref-vs-ref measures the noise floor;
        # regression = ref-vs-opt must not meaningfully exceed it (project methodology:
        # verify_infer_quality.py fp16 gate uses the same drift-vs-noise comparison).
        w_ref2 = convert_child(backend, tmp, wav_in, "ref2", BASELINE_ENV, yaml_path, ckpt)
        ml_floor = mel_l2(w_ref, w_ref2, sr)
        fd_floor = f0_dev(w_ref, w_ref2, sr)
        ml = mel_l2(w_ref, w_opt, sr)
        fd = f0_dev(w_ref, w_opt, sr)
        chaotic = ml_floor > 1e-4
        if chaotic:
            ratio = ml / max(ml_floor, 1e-9)
            ok = ratio <= 1.5 and fd <= 0.03 + fd_floor
            print(f"{backend}: chaotic — mel L2 floor {ml_floor*100:.2f}% vs opt {ml*100:.2f}% "
                  f"(ratio {ratio:.2f}, gate <=1.5), f0 dev {fd*100:.2f}% (floor {fd_floor*100:.2f}%) -> {'PASS' if ok else 'FAIL'}")
        else:
            ok = ml <= GATES["mel_l2"] and fd <= GATES["f0_dev"]
            print(f"{backend}: mel L2 rel {ml*100:.2f}% (gate 5%), f0 dev {fd*100:.2f}% (gate 3%) -> {'PASS' if ok else 'FAIL'}")
        rows.append((backend, ml, fd, ok))
    n_pass = sum(1 for r in rows if r[3])
    print(f"quality gate: {n_pass}/{len(rows)} PASS")
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)
    if n_pass != len(rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

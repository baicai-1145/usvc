"""CPU inference benchmark: RTF / x-realtime for all 6 backends through the real
InferenceEngine on CPU, plus optional fp32-quality gates.

Usage:
    CUDA_VISIBLE_DEVICES="" python benchmarks/bench_cpu_infer.py --backend sovits [--reps 3] [--infer-kwargs ...]
    CUDA_VISIBLE_DEVICES="" python benchmarks/bench_cpu_infer.py --all --out .tmp/infer.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import torch

warnings.filterwarnings("ignore")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "benchmarks"))

from verify_infer_e2e import BACKEND_OPTS, make_ckpt_yaml, synth_test_wav  # noqa: E402

INFER_BACKENDS = ("rift_dit", "ddsp6", "diffusion", "reflow_vae", "sovits", "rvc")
DURATION = 2.0


def infer_cpu(backend: str, tmp: Path, reps: int, warmup: int, half: bool = False,
              steps: int = None, engine_kwargs: dict = None) -> dict:
    from usvc.infer.engine import InferenceEngine
    import soundfile as sf

    yaml_path, ckpt = make_ckpt_yaml(tmp, backend, BACKEND_OPTS[backend], f"{backend}_bench.ckpt")
    inp = tmp / "in.wav"
    if not inp.exists():
        synth_test_wav(inp, duration=DURATION)
    info = sf.info(str(inp))
    dur = info.frames / info.samplerate

    kw = dict(engine_kwargs or {})
    eng = InferenceEngine(yaml_path, ckpt, device="cpu", half=half, **kw)
    ckw = {}
    if steps is not None:
        ckw["steps"] = steps
    for _ in range(warmup):
        eng.convert(str(inp), spk=0, trans=0, **ckw)
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        eng.convert(str(inp), spk=0, trans=0, **ckw)
        times.append(time.perf_counter() - t0)
    med = statistics.median(times)
    return {
        "backend": backend, "input_dur_s": round(dur, 2),
        "ms_median": round(med * 1000, 1),
        "ms_min": round(min(times) * 1000, 1),
        "rtf": round(med / dur, 3),
        "x_realtime": round(dur / med, 3),
        "half": half, "threads": torch.get_num_threads(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--half", action="store_true")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--keep-tmp", action="store_true")
    ap.add_argument("--duration", type=float, default=2.0, help="synthetic input duration (s)")
    args = ap.parse_args()

    global DURATION
    DURATION = float(args.duration)
    backends = INFER_BACKENDS if args.all else [args.backend]
    tmp = Path(tempfile.mkdtemp(prefix="usvc_cpu_infer_"))
    results = {}
    for b in backends:
        try:
            r = infer_cpu(b, tmp, args.reps, args.warmup, half=args.half, steps=args.steps)
            results[b] = r
            print(f"[OK] {b:<12} RTF {r['rtf']:>7.3f}  x{r['x_realtime']:>6.2f}  ({r['ms_median']:.0f} ms)", flush=True)
        except Exception as e:
            results[b] = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
            print(f"[FAIL] {b:<10} {type(e).__name__}: {str(e)[:200]}", flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(results, open(args.out, "w"), indent=2)
    if not args.keep_tmp:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()

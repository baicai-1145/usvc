"""RVC graph inference benchmark.

Measures normal convert latency and the graph model stage with dynamic batch
waves. Feature extraction is performed once before a model-stage wave so the
batching result isolates the optimized RVC generator service path.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "benchmarks" / "results"


def timed(fn, reps=5, warmup=2):
    for _ in range(warmup):
        fn()
    vals = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        vals.append((time.perf_counter() - t0) * 1000)
    return statistics.median(vals), vals


def engine(config, ckpt, half=False):
    from usvc.infer.engine import InferenceEngine
    return InferenceEngine(config, ckpt, device="cuda", half=half)


def prepare(eng, input_wav):
    from usvc.backends.rvc.model import RVCModel
    feat = eng.features.extract(input_wav)
    units = feat["units"].to("cuda")
    f0 = feat["f0"].to("cuda").float()
    T = min(units.shape[0], f0.shape[0])
    units, f0 = units[:T], f0[:T]
    pitch = RVCModel.f0_to_coarse(f0.unsqueeze(0)).long()
    return units.unsqueeze(0), pitch, f0.unsqueeze(0)


def run_wave(eng, tensors, streams):
    units, pitch, f0 = tensors
    gi = eng._graphed_rvc
    if gi is None:
        raise RuntimeError("RVC graph was not initialized")
    max_b = max(gi.batch_sizes)
    outs = []
    for start in range(0, streams, max_b):
        b = min(max_b, streams - start)
        outs.append(gi.infer(units.expand(b, -1, -1),
                             torch.full((b,), units.shape[1], device="cuda", dtype=torch.long),
                             pitch.expand(b, -1), f0.expand(b, -1),
                             torch.zeros(b, device="cuda", dtype=torch.long)))
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--input", default=".tmp/clip.wav")
    ap.add_argument("--levels", default="1,8,32,100")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", default="rvc_infer_opt.json")
    args = ap.parse_args()
    levels = [int(x) for x in args.levels.split(",")]
    import soundfile as sf
    dur = sf.info(args.input).frames / sf.info(args.input).samplerate
    result = {"input_duration_s": dur, "levels": levels}

    eng = engine(args.config, args.ckpt)
    assert eng._graphed_rvc is not None
    # End-to-end latency includes feature extraction and generator graph replay.
    med, vals = timed(lambda: eng.convert(args.input), args.reps, 1)
    result["e2e_graph"] = {"ms": round(med, 3), "rtf": round(med / 1000 / dur, 5),
                           "x_realtime": round(dur / (med / 1000), 2),
                           "times_ms": [round(x, 2) for x in vals]}
    tensors = prepare(eng, args.input)
    rows = {}
    for n in levels:
        # Warmup/capture is excluded from timed service waves.
        run_wave(eng, tensors, n)
        med, vals = timed(lambda n=n: run_wave(eng, tensors, n), args.reps, 0)
        wall = med / 1000
        rows[str(n)] = {"wall_s": round(wall, 6),
                        "aggregate_x_realtime": round(n * dur / wall, 2),
                        "per_stream_rtf": round(wall / dur, 5),
                        "times_ms": [round(x, 2) for x in vals]}
    result["dynamic_batch_model_stage"] = rows
    del eng
    torch.cuda.empty_cache()

    # Eager reference is measured sequentially at the same concurrency levels.
    eager_cfg = str(Path(args.config).with_name(Path(args.config).stem + "_eager.yaml"))
    import yaml
    cfg = yaml.safe_load(Path(args.config).read_text())
    cfg.setdefault("backend_opts", {})["infer_cuda_graph"] = False
    cfg["backend_opts"]["infer_dtype"] = "fp32"
    Path(eager_cfg).write_text(yaml.safe_dump(cfg))
    ref = engine(eager_cfg, args.ckpt)
    eager_rows = {}
    for n in levels:
        def run_seq(n=n):
            for _ in range(n):
                ref.convert(args.input)
        if n > 32:
            eager_rows[str(n)] = {"skipped": "sequential eager reference capped at 32"}
            continue
        med, vals = timed(run_seq, args.reps, 1)
        wall = med / 1000
        eager_rows[str(n)] = {"wall_s": round(wall, 6),
                              "aggregate_x_realtime": round(n * dur / wall, 2),
                              "per_stream_rtf": round(wall / dur, 5),
                              "times_ms": [round(x, 2) for x in vals]}
    result["eager_sequential"] = eager_rows
    out = RESULTS / args.out
    out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()

"""Benchmark the persistent CPU inference pool on a batch of files (Round 2, item 2).

Compares:
  serial      : one engine, N files one after another (threads tuned like production)
  pool P×T    : P worker processes, T torch threads each, files split across workers
                 (pool is warmed once; the measured region excludes that cold start)

Usage:
    CUDA_VISIBLE_DEVICES="" python benchmarks/bench_cpu_infer_pool.py \
        --backend sovits --files 6 --duration 5 --procs 3 --threads 2
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "benchmarks"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="sovits")
    ap.add_argument("--files", type=int, default=6)
    ap.add_argument("--duration", type=float, default=5.0)
    ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import torch
    from verify_infer_e2e import BACKEND_OPTS, make_ckpt_yaml, synth_test_wav

    tmp = REPO / ".tmp" / "pool_bench"
    tmp.mkdir(parents=True, exist_ok=True)
    cfg_path, ckpt = make_ckpt_yaml(tmp, args.backend, BACKEND_OPTS[args.backend],
                                   f"{args.backend}.ckpt")
    files = []
    for i in range(args.files):
        f = tmp / f"in{i}.wav"
        if not f.exists():
            synth_test_wav(f, duration=args.duration)
        files.append(f)

    # --- serial reference (threads chosen the way the engine picks them) ---
    torch.set_num_threads(4)
    from usvc.infer.engine import InferenceEngine
    eng = InferenceEngine(cfg_path, ckpt, device="cpu", half=False)
    eng.convert(str(files[0]), spk=0, trans=0)
    t0 = time.perf_counter()
    for f in files:
        eng.convert(str(f), spk=0, trans=0)
    serial = time.perf_counter() - t0
    del eng
    import gc
    gc.collect()

    # --- persistent pool ---
    from usvc.infer._cpu_pool import map_files, shutdown, warmup
    t_warm = time.perf_counter()
    warmup(args.procs, args.threads, cfg_path, ckpt)
    warm_s = time.perf_counter() - t_warm
    out_dir = tmp / "out"
    t0 = time.perf_counter()
    map_files(files, out_dir, procs=args.procs, threads=args.threads,
              cfg_path=cfg_path, ckpt_path=ckpt, kwargs={"spk": 0, "trans": 0})
    pool_s = time.perf_counter() - t0
    shutdown()

    audio_s = args.files * args.duration
    out = {"backend": args.backend, "files": args.files, "duration_s": args.duration,
           "procs": args.procs, "threads": args.threads,
           "serial_s": round(serial, 2), "serial_xRT": round(audio_s / serial, 3),
           "pool_s": round(pool_s, 2), "pool_xRT": round(audio_s / pool_s, 3),
           "speedup": round(serial / pool_s, 2), "pool_cold_start_s": round(warm_s, 2)}
    print(json.dumps(out, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(out, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()

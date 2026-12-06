"""Serialized A/B training benchmark driver: runs configs one at a time, kills the process
group on timeout, writes per-config json into benchmarks/results/cmp_<tag>.json.

Usage: python benchmarks/cmp_train.py clgraph graph eager --batch 32 --frames 64
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

CONFIGS = {
    "eager":    {},
    "graph":    {"cuda_graph_step": True},
    "clgraph":  {"cuda_graph_step": True, "channels_last_disc": True, "channels_last_gen": True},
    "clonly":   {"channels_last_disc": True, "channels_last_gen": True},
}

ENV = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")


def run(tag, batch, frames, steps, warmup, workers, extra=None):
    opts = dict(CONFIGS[tag])
    if extra:
        opts.update(extra)
    out = REPO / "benchmarks" / "results" / f"cmp_{tag}_b{batch}f{frames}.json"
    cmd = [sys.executable, "benchmarks/baseline_train.py", "--ds", "data/m4s_packed",
           "--steps", str(steps), "--batch-size", str(batch), "--max-frames", str(frames),
           "--warmup", str(warmup), "--num-workers", str(workers), "--out", out.name]
    if opts:
        cmd += ["--backend-opts", json.dumps(opts)]
    log = open(REPO / ".tmp/trainopt/logs" / f"cmp_{tag}_b{batch}f{frames}.log", "w")
    pass
    p = subprocess.Popen(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, env=ENV,
                         start_new_session=True)
    try:
        rc = p.wait(timeout=800)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        rc = -9
    log.close()
    if out.exists():
        d = json.loads(out.read_text())
        keys = ("ms_per_step_median", "samples_per_s", "vram_peak_mb", "steps_measured")
        print(f"{tag} b{batch}f{frames}: " + " ".join(f"{k}={d.get(k)}" for k in keys)
              + f" util={(d.get('gpu') or {}).get('gpu_util_mean')}")
        return d
    tail = "".join(open(REPO / ".tmp/trainopt/logs" / f"cmp_{tag}_b{batch}f{frames}.log").readlines()[-8:])
    print(f"{tag} b{batch}f{frames}: FAILED rc={rc}\n{tail[-500:]}")
    return None


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("tags", nargs="+")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--frames", type=int, default=64)
    ap.add_argument("--steps", type=int, default=45)
    ap.add_argument("--warmup", type=int, default=12)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    for t in a.tags:
        run(t, a.batch, a.frames, a.steps, a.warmup, a.workers)


if __name__ == "__main__":
    main()

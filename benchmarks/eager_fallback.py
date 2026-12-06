"""task-17 — torch eager fallback / no-triton full-pipeline verification driver.

Simulates a machine without triton (Windows without triton-windows, or a CPU-torch
Linux box) by putting `.tmp/task17/nopythontriton` on PYTHONPATH — its
sitecustomize.py shadows the triton package exactly like an uninstalled one
(find_spec returns a broken-loader spec; plain `import triton` raises
ModuleNotFoundError). Every measurement runs in a subprocess so the block is
active before torch initializes.

Matrix (all on the exclusive RTX 3080 Ti, sequential):
  train:   per-backend default config, no-triton vs with-triton control
  infer:   per-backend default production config, no-triton; baseline-equivalent
           sampler steps for diffusion/rift; sovits also measured with
           infer_cuda_graph disabled (pure eager path)
Regression anchor: RESULTS.md §2/§6.2/§6.3 baseline columns.

Usage:
  python benchmarks/eager_fallback.py train [--backends a,b] [--mode notriton|triton]
  python benchmarks/eager_fallback.py infer [--backends a,b]
  python benchmarks/eager_fallback.py summary
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "benchmarks" / "results"
T17 = REPO / ".tmp" / "task17"
BLOCKDIR = T17 / "nopythontriton"
CLIP = REPO / ".tmp" / "clip.wav"

# per-backend train spec: (config, batch, frames, dataset, steps, warmup)
# batch/frames match the §6.2 baseline-saturation configs (or documented frontier)
TRAIN_SPEC = {
    "sovits":    dict(cfg="configs/sovits.yaml", batch=16, frames=64, ds="data/m4s_packed", steps=40, warmup=10),
    "rvc":       dict(cfg="configs/rvc.yaml", batch=16, frames=512, ds="data/m4s_packed", steps=35, warmup=8),
    "ddsp6":     dict(cfg="configs/ddsp6.yaml", batch=224, frames=256, ds="data/m4s_bk", steps=30, warmup=8),
    "diffusion": dict(cfg="configs/diffusion.yaml", batch=192, frames=256, ds="data/m4s_bk", steps=30, warmup=8),
    "rift_dit":  dict(cfg="configs/rift_dit_finetune.yaml", batch=96, frames=256, ds="data/m4s_bk", steps=30, warmup=8),
    "reflow_vae": dict(cfg="configs/reflow_vae.yaml", batch=384, frames=172, ds="data/m4s_bk", steps=30, warmup=8),
}

BASELINE_TRAIN = {  # RESULTS.md §2 / §6.2 (eager, pre-optimization)
    # ms/step, samples/s at the given batch/frames
    "sovits_b16f64": dict(ms=356.96, sps=1444279.0, precision="bf16-mixed"),
    "rvc_b48fX": dict(ms=558.59, sps=2810100.0, precision="fp32"),
    "ddsp6_b224": dict(ms=301.41, sps=48758000.0, precision="fp32"),
    "diffusion_b192": dict(ms=301.29, sps=83483300.0, precision="fp32"),
    "rift_dit_b96": dict(ms=250.46, sps=50133600.0, precision="fp32"),
    "reflow_vae_b384": dict(ms=232.64, sps=145308400.0, precision="fp32"),  # §6.2 curve point
}

BASELINE_INFER = {  # RESULTS.md §3 / §6.3 (fp32, pre-optimization)
    "sovits": dict(ms=85.8, rtf=0.0127, note="§3 fp32; base-commit re-measure 129.1 ms (task-4)"),
    "rvc": dict(ms=125.8, rtf=0.0186),
    "ddsp6": dict(ms=95.9, rtf=0.0142),
    "diffusion": dict(ms=1045.4, rtf=0.1548, note="100 denoiser evals (infer_speedup=10)"),
    "rift_dit": dict(ms=926.8, rtf=0.1372, note="legacy sampler config"),
    "reflow_vae": dict(ms=100.5, rtf=0.0149, note="legacy step configuration"),
}


def env_for(mode: str) -> dict:
    env = dict(os.environ)
    if mode == "notriton":
        pp = str(BLOCKDIR)
        env["PYTHONPATH"] = pp + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    else:
        env.pop("PYTHONPATH", None)
    env["PYTHONWARNINGS"] = "ignore"
    return env


def run(cmd: list[str], mode: str, log: Path, timeout=3600):
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as f:
        t0 = time.time()
        r = subprocess.run(cmd, cwd=REPO, env=env_for(mode), stdout=f,
                           stderr=subprocess.STDOUT, timeout=timeout)
    return r.returncode, round(time.time() - t0, 1)


def out_name(*parts) -> Path:
    return RESULTS / ("eagerfb_" + "_".join(str(p) for p in parts) + ".json")


def train_one(backend: str, mode: str) -> dict:
    spec = TRAIN_SPEC[backend]
    ckpt = T17 / f"ck_{backend}.ckpt"
    out = out_name("train", backend, mode)
    cmd = [sys.executable, str(REPO / "benchmarks" / "baseline_backends.py"), "train",
           "--ds", spec["ds"], "--backend", backend,
           "--steps", str(spec["steps"]), "--batch-size", str(spec["batch"]),
           "--max-frames", str(spec["frames"]),
           "--warmup", str(spec["warmup"]),
           "--save-ckpt", str(ckpt),
           "--out", str(out)]
    if backend == "sovits":
        # baseline_backends only covers the 5 non-sovits backends; sovits uses baseline_train
        cmd = [sys.executable, str(REPO / "benchmarks" / "baseline_train.py"),
               "--ds", spec["ds"], "--steps", str(spec["steps"]),
               "--batch-size", str(spec["batch"]), "--max-frames", str(spec["frames"]),
               "--save-ckpt", str(ckpt),
               "--out", str(out)]
    log = T17 / f"log_train_{backend}_{mode}.txt"
    if out.exists():
        return json.loads(out.read_text()) if backend == "sovits" else json.loads(out.read_text())["train"][backend]
    rc, el = run(cmd, mode, log)
    if not out.exists():
        return {"error": f"rc={rc}, no result file", "log": str(log)}
    return json.loads(out.read_text()) if backend == "sovits" else json.loads(out.read_text())["train"][backend]


def infer_one(backend: str, mode: str, ckpt: str, steps: int = None,
              config: str = None, tag: str = "") -> dict:
    out = out_name("infer", backend, mode + (f"_{tag}" if tag else ""))
    cmd = [sys.executable, str(REPO / "benchmarks" / "baseline_backends.py"), "infer",
           "--backend", backend, "--ckpt", ckpt, "--input", str(CLIP),
           "--reps", "5", "--warmup", "2", "--out", str(out)]
    if config:
        cmd += ["--config", config]
    if steps is not None:
        cmd += ["--steps", str(steps)]
    log = T17 / f"log_infer_{backend}_{mode}{tag}.txt"
    if out.exists():
        return json.loads(out.read_text())["infer"][backend]
    rc, el = run(cmd, mode, log)
    if not out.exists():
        return {"error": f"rc={rc}, no result file", "log": str(log)}
    return json.loads(out.read_text())["infer"][backend]


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    pt = sub.add_parser("train")
    pt.add_argument("--backends", default=",".join(TRAIN_SPEC))
    pt.add_argument("--modes", default="notriton,triton")
    pi = sub.add_parser("infer")
    pi.add_argument("--backends", default="rvc,ddsp6,diffusion,rift_dit,reflow_vae")
    ps = sub.add_parser("summary")
    a = ap.parse_args()

    if a.cmd == "train":
        for backend in a.backends.split(","):
            for mode in a.modes.split(","):
                print(f"[train] {backend} / {mode} ...", flush=True)
                r = train_one(backend, mode)
                ms = r.get("ms_per_step_median") or r.get("ms_per_step")
                print(f"  -> {ms} ms/step  sps={r.get('samples_per_s')}  err={r.get('error')}", flush=True)
    elif a.cmd == "infer":
        print("use the explicit per-backend driver in the task notes", flush=True)
    elif a.cmd == "summary":
        rows = {}
        for f in sorted(RESULTS.glob("eagerfb_*.json")):
            rows[f.name] = json.loads(f.read_text())
        print(json.dumps({k: v for k, v in rows.items()}, indent=1)[:4000])


if __name__ == "__main__":
    main()

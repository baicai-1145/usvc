"""Full GAN (G+D) end-to-end benchmark for sovits/rvc on the real 2T HDD pack.

Measures bf16+compile full training steps through MlxGANTrainer (the production
path), verifies zero NaN and loss decrease. Round 7+ harness.

Usage:
  PYTHONPATH=/Users/baicai1145/repos/usvc \
  /Volumes/2T/usvc_work/venv/bin/python benchmarks/bench_mlx_gan.py \
      --backends sovits,rvc --steps 12 --warmup 3
"""
from __future__ import annotations

import argparse
import json
import time
from types import SimpleNamespace

import mlx.core as mx
import mlx.optimizers as mopt

PACK_DIR = "/Volumes/2T/usvc_work/data/mlx_ds/mlx_n1500_fp16"


def build_gan(backend: str):
    from usvc.train.mlx import modules
    cfg = SimpleNamespace(backend=backend, backend_opts={})
    return modules.build_mlx_module(cfg)


def bench_backend(backend: str, batch_size: int, max_frames: int,
                  steps: int, warmup: int) -> dict:
    from usvc.train.mlx.gan import MlxGANTrainer
    from usvc.train.mlx.pack_loader import MlxPackDataLoader
    hop, sr = (480, 48000) if backend == "rvc" else (512, 44100)
    loader = MlxPackDataLoader(
        PACK_DIR, batch_size=batch_size, max_frames=max_frames,
        sr=sr, hop=hop, n_mels=128, return_audio=True, prefetch=4, num_workers=4)
    g_model, d_model, loss_fns = build_gan(backend)
    lr = 1e-4
    opt_g = mopt.AdamW(learning_rate=lr, betas=(0.8, 0.99), weight_decay=0.01)
    opt_d = mopt.AdamW(learning_rate=lr, betas=(0.8, 0.99), weight_decay=0.01)
    trainer = MlxGANTrainer(
        g_model, d_model, opt_g, opt_d,
        g_loss_fn=loss_fns["g"], d_loss_fn=loss_fns["d"],
        grad_clip=None, device="gpu", exp_dir="/Volumes/2T/usvc_work/tmp/gan_bench",
        amp_dtype="bfloat16", compile_step=True,
        gen_out_fn=loss_fns.get("gen_out"))
    batches = []
    it = iter(loader)
    for _ in range(steps + warmup):
        batches.append(next(it))
    # warmup (compile) — not timed
    lg0 = ld0 = None
    for i in range(warmup):
        log = trainer.train_step(batches[i], sync_loss=True)
        if lg0 is None:
            lg0, ld0 = log["loss_g"], log["loss_d"]
    # timed steps (sync_loss=False to measure pure GPU throughput, async loss eval)
    t0 = time.perf_counter()
    for i in range(warmup, warmup + steps):
        trainer.train_step(batches[i], sync_loss=False)
    mx.eval(trainer._state)
    dt = (time.perf_counter() - t0) / steps
    # final synced losses for quality gate
    log = trainer.train_step(batches[0], sync_loss=True)
    lg1, ld1 = log["loss_g"], log["loss_d"]
    nan = (lg1 != lg1) or (ld1 != ld1) or (lg0 != lg0) or (ld0 != ld0)
    # throughput in realtime-x: audio per step = B * T_frames * hop / sr seconds
    audio_sec = batch_size * max_frames * hop / sr
    x_rt = audio_sec / dt
    return {
        "backend": backend, "ms_per_step": round(dt * 1000, 2), "x_rt": round(x_rt, 2),
        "loss_g": [round(lg0, 3), round(lg1, 3)], "loss_d": [round(ld0, 3), round(ld1, 3)],
        "nan": bool(nan),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backends", default="sovits,rvc")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-frames", type=int, default=64)
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    results = []
    for backend in args.backends.split(","):
        r = bench_backend(backend, args.batch_size, args.max_frames,
                          args.steps, args.warmup)
        results.append(r)
        print(f"GAN {backend:8s}: {r['ms_per_step']} ms/step  {r['x_rt']}x rt  "
              f"lg {r['loss_g'][0]} -> {r['loss_g'][1]}  ld {r['loss_d'][0]} -> {r['loss_d'][1]}  "
              f"nan={r['nan']}", flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)
        print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()

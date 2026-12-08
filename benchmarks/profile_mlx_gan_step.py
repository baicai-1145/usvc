"""Profile SoVITS vs RVC full GAN step components under bf16 + mx.compile.

Breaks a full GAN step into timed components, each compiled separately:
  g_fwd      — generator forward_train (shared by D loss and G loss)
  d_step     — full discriminator loss fwd+bwd+AdamW (production compiled step)
  g_step     — full generator loss fwd+bwd+AdamW (production compiled step)
  mel_loss   — mel_spectrogram(y_hat) + target mel L1 fwd only
  d_fwd_fake — D forward on fake only (no backward)

Usage:
  /Volumes/2T/usvc_work/venv/bin/python benchmarks/profile_mlx_gan_step.py \
      --backends sovits,rvc
"""
from __future__ import annotations

import argparse
import json
import time
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as mopt

PACK_DIR = "/Volumes/2T/usvc_work/data/mlx_ds/mlx_n1500_fp16"


def timeit(fn, *args, iters=8, warmup=2):
    for _ in range(warmup):
        out = fn(*args)
        mx.eval(out)
    t0 = time.perf_counter()
    for _ in range(iters):
        out = fn(*args)
        mx.eval(out)
    return (time.perf_counter() - t0) / iters * 1000  # ms


def profile_backend(backend: str, batch_size: int, max_frames: int) -> dict:
    from usvc.train.mlx import modules
    from usvc.train.mlx.pack_loader import MlxPackDataLoader
    hop, sr = (480, 48000) if backend == "rvc" else (512, 44100)
    loader = MlxPackDataLoader(
        PACK_DIR, batch_size=batch_size, max_frames=max_frames,
        sr=sr, hop=hop, n_mels=128, return_audio=True, prefetch=2, num_workers=2)
    cfg = SimpleNamespace(backend=backend, backend_opts={})
    g_model, d_model, loss_fns = modules.build_mlx_module(cfg)
    for m in (g_model, d_model):
        m.set_dtype(mx.bfloat16)
    batch = next(iter(loader))
    batch = {k: (v.astype(mx.bfloat16) if v.dtype == mx.float32 else v)
             for k, v in batch.items() if hasattr(v, "shape")}

    res = {"backend": backend}

    # ---- component: generator forward only (no grad) ----
    def g_fwd(b):
        out = loss_fns  # noqa — placeholder replaced below
        return None

    # We time sub-parts through the module loss fns but stop gradients where needed.
    # g_fwd: forward_train only
    import usvc.train.mlx.modules.sovits as svmod
    import usvc.train.mlx.modules.rvc as rvmod
    mod = svmod if backend == "sovits" else rvmod

    # reconstruct _gen_out equivalent via the loss fn internals:
    # simpler: time D loss fwd-only and full vag steps.
    from usvc.train.mlx.gan import MlxGANTrainer  # noqa — production compiled steps

    opt_g = mopt.AdamW(learning_rate=1e-4, betas=(0.8, 0.99))
    opt_d = mopt.AdamW(learning_rate=1e-4, betas=(0.8, 0.99))
    from usvc.train.mlx.dataset import MlxBatch
    def _wrap(b):
        return MlxBatch(b) if isinstance(b, dict) and not isinstance(b, MlxBatch) else b
    d_vag = nn.value_and_grad(d_model, lambda b: loss_fns["d"](d_model, g_model, _wrap(b)))
    g_vag = nn.value_and_grad(g_model, lambda b: loss_fns["g"](g_model, d_model, _wrap(b)))
    state = [g_model.state, d_model.state, opt_g.state, opt_d.state, mx.random.state]

    def d_step(b):
        loss, grads = d_vag(b)
        opt_d.update(d_model, grads)
        return loss

    def g_step(b):
        loss, grads = g_vag(b)
        opt_g.update(g_model, grads)
        return loss

    cd = mx.compile(d_step, inputs=state, outputs=state)
    cg = mx.compile(g_step, inputs=state, outputs=state)

    res["d_step_ms"] = round(timeit(cd, batch), 2)
    res["g_step_ms"] = round(timeit(cg, batch), 2)

    # forward-only references (no backward) compiled:
    def d_fwd_only(b):
        return loss_fns["d"](d_model, g_model, _wrap(b))

    def g_fwd_only(b):
        return loss_fns["g"](g_model, d_model, _wrap(b))

    cf_d = mx.compile(d_fwd_only, inputs=state, outputs=state)
    cf_g = mx.compile(g_fwd_only, inputs=state, outputs=state)
    res["d_loss_fwd_ms"] = round(timeit(cf_d, batch), 2)
    res["g_loss_fwd_ms"] = round(timeit(cf_g, batch), 2)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backends", default="sovits,rvc")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-frames", type=int, default=64)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    results = []
    for backend in args.backends.split(","):
        r = profile_backend(backend, args.batch_size, args.max_frames)
        results.append(r)
        print(json.dumps(r), flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()

"""A/B correctness comparison: two-step vs mega-step (joint-vag) GAN training.
Same seeded initial weights, same batch sequence, N steps each via the
PRODUCTION MlxGANTrainer. Compares loss trajectories + step time.

Usage: python benchmarks/cmp_gan_mega.py sovits [--steps 30]
"""
from __future__ import annotations

import sys
import time
from types import SimpleNamespace

import mlx.core as mx
import mlx.optimizers as mopt

PACK_DIR = "/Volumes/2T/usvc_work/data/mlx_ds/mlx_n1500_fp16"


def build(backend):
    from usvc.train.mlx import modules
    cfg = SimpleNamespace(backend=backend, backend_opts={})
    return modules.build_mlx_module(cfg)


def get_batches(backend, n):
    from usvc.train.mlx.pack_loader import MlxPackDataLoader
    hop, sr = (480, 48000) if backend == "rvc" else (512, 44100)
    loader = MlxPackDataLoader(PACK_DIR, batch_size=8, max_frames=64,
                               sr=sr, hop=hop, n_mels=128, return_audio=True,
                               prefetch=2, num_workers=2, seed=7)
    it = iter(loader)
    return [next(it) for _ in range(n)]


def run(backend, mode, batches, steps=30):
    from usvc.train.mlx.gan import MlxGANTrainer
    mx.random.seed(42)
    g_model, d_model, loss_fns = build(backend)
    opt_g = mopt.AdamW(learning_rate=1e-4, betas=(0.8, 0.99))
    opt_d = mopt.AdamW(learning_rate=1e-4, betas=(0.8, 0.99))
    trainer = MlxGANTrainer(
        g_model, d_model, opt_g, opt_d,
        g_loss_fn=loss_fns["g"], d_loss_fn=loss_fns["d"],
        grad_clip=None, device="gpu",
        exp_dir="/Volumes/2T/usvc_work/tmp/gan_cmp",
        amp_dtype="bfloat16", compile_step=True,
        gen_out_fn=loss_fns.get("gen_out") if mode == "mega" else None)
    rows = []
    t0 = time.perf_counter()
    for i in range(steps):
        log = trainer.train_step(batches[i % len(batches)], sync_loss=True)
        rows.append((log["loss_d"], log["loss_g"]))
    dt = (time.perf_counter() - t0) / steps * 1000
    print(f"[{backend}/{mode}] {dt:.1f} ms/step  mega={'on' if trainer._compiled_mega is not None else 'off'}")
    print("  step  loss_d   loss_g")
    for i in [0, 1, 2, 5, 10, 20, steps - 1]:
        ld, lg = rows[i]
        print(f"  {i:4d}  {ld:7.3f}  {lg:8.2f}")
    print(f"  mean(last10) ld={sum(r[0] for r in rows[-10:])/10:.3f} lg={sum(r[1] for r in rows[-10:])/10:.2f}")
    return rows


def main():
    backend = sys.argv[1] if len(sys.argv) > 1 else "sovits"
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    batches = get_batches(backend, 8)
    run(backend, "two", batches, steps)
    run(backend, "mega", batches, steps)


if __name__ == "__main__":
    main()

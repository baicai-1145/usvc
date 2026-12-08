"""Component-level profiler for the mega-step GAN (sovits/rvc).
Times, each compiled separately with shared state inputs:
  gen_fwd        gen_out forward only
  joint_fwd      joint loss fwd only (gen + d_loss + g_loss)
  joint_vag      joint value_and_grad (fwd+bwd, no optimizer)
  mel_only       mel_spectrogram(y_hat) fwd+bwd alone
  d_fwd_real     D real-data forward only
  d_fwd_fake     D fake forward only
"""
from __future__ import annotations

import sys
import time
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as mopt
import mlx.utils as mutils

PACK_DIR = "/Volumes/2T/usvc_work/data/mlx_ds/mlx_n1500_fp16"


def timeit(fn, *args, iters=8, warmup=2):
    for _ in range(warmup):
        out = fn(*args)
        mx.eval(out)
    t0 = time.perf_counter()
    for _ in range(iters):
        out = fn(*args)
        mx.eval(out)
    return (time.perf_counter() - t0) / iters * 1000


def main():
    backend = sys.argv[1] if len(sys.argv) > 1 else "sovits"
    from usvc.train.mlx import modules
    from usvc.train.mlx.pack_loader import MlxPackDataLoader
    from usvc.train.mlx.dataset import MlxBatch
    hop, sr = (480, 48000) if backend == "rvc" else (512, 44100)
    loader = MlxPackDataLoader(PACK_DIR, batch_size=8, max_frames=64,
                               sr=sr, hop=hop, n_mels=128, return_audio=True,
                               prefetch=2, num_workers=2, seed=7)
    cfg = SimpleNamespace(backend=backend, backend_opts={})
    mx.random.seed(42)
    g_model, d_model, loss_fns = modules.build_mlx_module(cfg)
    for m in (g_model, d_model):
        m.set_dtype(mx.bfloat16)
    raw = next(iter(loader))
    batch = {k: (v.astype(mx.bfloat16) if v.dtype == mx.float32 else v)
             for k, v in raw.items() if hasattr(v, "shape")}
    gen_out = loss_fns["gen_out"]
    state = [g_model.state, d_model.state, mx.random.state]

    def _wrap(b):
        return MlxBatch(b) if isinstance(b, dict) and not isinstance(b, MlxBatch) else b

    res = {}

    # 1. gen fwd only
    def gen_fwd(b):
        out = gen_out(g_model, _wrap(b))
        return out["wave_gen"].sum()
    res["gen_fwd_ms"] = round(timeit(mx.compile(gen_fwd, inputs=state, outputs=state), batch), 2)

    # 2. joint fwd only (mimics mega forward surface)
    def _sg(tree):
        return mutils.tree_map(mx.stop_gradient, tree)

    def joint_fwd(b):
        bb = _wrap(b)
        out = gen_out(g_model, bb)
        ld = loss_fns["d"](d_model, g_model, bb, out=out)
        saved = d_model.trainable_parameters()
        d_model.update(_sg(saved))
        lg = loss_fns["g"](g_model, d_model, bb, out=out)
        d_model.update(saved)
        return ld + lg
    res["joint_fwd_ms"] = round(timeit(mx.compile(joint_fwd, inputs=state, outputs=state), batch), 2)

    # 3. joint value_and_grad (fwd+bwd)
    def _joint(pg, pd, b):
        bb = _wrap(b)
        g_model.update(pg)
        out = gen_out(g_model, bb)
        d_model.update(pd)
        ld = loss_fns["d"](d_model, g_model, bb, out=out)
        d_model.update(_sg(pd))
        lg = loss_fns["g"](g_model, d_model, bb, out=out)
        return ld + lg
    jvag = mx.value_and_grad(_joint, argnums=(0, 1))

    def joint_step(b):
        pg = g_model.trainable_parameters()
        pd = d_model.trainable_parameters()
        val, grads = jvag(pg, pd, b)
        g_model.update(pg)
        d_model.update(pd)
        # force grads into outputs (otherwise mx.compile DCEs the backward)
        flat = mopt.tree_flatten((grads[0], grads[1]))
        gsum = sum((g.astype(mx.float32) ** 2).sum() for _, g in flat)
        return val, gsum
    res["joint_vag_ms"] = round(timeit(mx.compile(joint_step, inputs=state, outputs=state), batch), 2)

    # 4. mel-only fwd+bwd on wave_gen (isolate STFT backward cost)
    from usvc.nn.mlx.stft import mel_spectrogram
    n_fft, n_mels = 2048, (128 if backend == "rvc" else 80)
    fmax = None if backend == "rvc" else 22050.0

    def mel_bw(b):
        bb = _wrap(b)
        out = gen_out(g_model, bb)
        wav = out["wave_gen"][..., 0].astype(mx.float32)

        def mel_loss(w):
            return mel_spectrogram(w, n_fft, n_mels, sr, hop, 2048, 0.0, fmax).sum()
        v, g = mx.value_and_grad(mel_loss)(wav)
        return v, (g * g).sum()   # force backward materialization
    res["gen_plus_mel_bw_ms"] = round(timeit(mx.compile(mel_bw, inputs=state, outputs=state), batch), 2)

    print(f"[{backend}] " + "  ".join(f"{k}={v}" for k, v in res.items()), flush=True)


if __name__ == "__main__":
    main()

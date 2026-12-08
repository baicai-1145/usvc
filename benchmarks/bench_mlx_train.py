"""MLX v3 7-backend training benchmark (2T HDD MlxPackDataLoader + bf16 + mx.compile + async_eval)."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

os.environ.setdefault("USVC_PRETRAINED_DIR", "/Volumes/2T/usvc_work/pretrained")

import mlx.core as mx
import mlx.optimizers as mopt
import numpy as np

from usvc.train.mlx.trainer import MlxTrainer
from usvc.train.mlx.pack_loader import MlxPackDataLoader


def _bench_train_one(
    name: str,
    model_fn,
    loss_fn,
    batch_gen,
    bs: int,
    mf: int,
    amp_dtype: str | None,
    compile_step: bool,
    steps: int = 20,
    warmup: int = 4,
    hop: int = 512,
    sr: int = 44100,
):
    mx.random.seed(42)
    m = model_fn()
    opt = mopt.AdamW(learning_rate=1e-4)
    exp_dir = Path(f"/Volumes/2T/usvc_work/tmp/mlx_train_{name}_{amp_dtype or 'fp32'}_{int(compile_step)}")
    trainer = MlxTrainer(m, opt, loss_fn, exp_dir=exp_dir, amp_dtype=amp_dtype, compile_step=compile_step)
    losses = []
    for _ in range(warmup):
        b = next(batch_gen)
        log = trainer.train_step(b, sync_loss=True)
        losses.append(log["loss"])

    t0 = time.perf_counter()
    for i in range(steps):
        b = next(batch_gen)
        sync = (i == steps - 1) or ((i + 1) % 10 == 0)
        log = trainer.train_step(b, sync_loss=sync)
        if sync:
            losses.append(log["loss"])
    mx.eval(trainer._state)
    wall = time.perf_counter() - t0
    shutil.rmtree(exp_dir, ignore_errors=True)

    ms = wall * 1000.0 / steps
    audio_s_per_step = bs * mf * hop / float(sr)
    x_rt = audio_s_per_step / (wall / steps)
    nan = any(np.isnan(x) or np.isinf(x) for x in losses)
    return {
        "bs": bs,
        "mf": mf,
        "amp": amp_dtype or "fp32",
        "compile": compile_step,
        "ms_step": round(ms, 2),
        "x_rt": round(x_rt, 2),
        "loss_start": round(float(losses[0]), 4),
        "loss_end": round(float(losses[-1]), 4),
        "nan": nan,
    }


def _infinite_loader(loader):
    while True:
        for b in loader:
            yield b


def _kl_loss(z_p, logs_q, m_p, logs_p, z_mask):
    z_p = z_p.astype(mx.float32)
    logs_q = logs_q.astype(mx.float32)
    m_p = m_p.astype(mx.float32)
    logs_p = logs_p.astype(mx.float32)
    z_mask = z_mask.astype(mx.float32)
    kl = logs_p - logs_q - 0.5 + 0.5 * ((z_p - m_p) ** 2) * mx.exp(-2.0 * logs_p)
    return mx.sum(kl * z_mask) / (mx.sum(z_mask) + 1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--backends",
        default="reflow_vae,reflow_shallow,rift_dit,diffusion,ddsp6,sovits,rvc",
    )
    ap.add_argument("--pack-dir", default="/Volumes/2T/usvc_work/data/mlx_ds/mlx_n1500_fp16")
    ap.add_argument("--out", default="/Users/baicai1145/repos/usvc/benchmarks/results/mlx_v3/train_7backends.json")
    args = ap.parse_args()
    backends = [s.strip() for s in args.backends.split(",") if s.strip()]

    pack_dir = args.pack_dir
    out = {"pack_dir": pack_dir, "train": {}}

    loader_mel_16 = _infinite_loader(MlxPackDataLoader(pack_dir, batch_size=16, max_frames=128, prefetch=4))
    loader_mel_32 = _infinite_loader(MlxPackDataLoader(pack_dir, batch_size=32, max_frames=128, prefetch=4))
    loader_wav_8 = _infinite_loader(MlxPackDataLoader(pack_dir, batch_size=8, max_frames=64, prefetch=4, return_audio=True))

    if "reflow_vae" in backends:
        from usvc.nn.mlx.backends.reflow_vae import ReflowVAEModel
        rv_model = lambda: ReflowVAEModel(n_units=768, n_spk=10, out_dims=128)
        def rv_loss(m, b):
            r = m.forward_loss(b["units"], b["f0"], b["volume"], b["spk_id"], b["mel"])
            return r[0] if isinstance(r, tuple) else r
        base = _bench_train_one("reflow_vae", rv_model, rv_loss, loader_mel_16, 16, 128, None, False, steps=15, warmup=3)
        opt = _bench_train_one("reflow_vae", rv_model, rv_loss, loader_mel_32, 32, 128, "bfloat16", True, steps=25, warmup=5)
        out["train"]["reflow_vae"] = {"base_fp32_eager": base, "opt_bf16_compile": opt}
        print("TRAIN reflow_vae    :", out["train"]["reflow_vae"], flush=True)

    if "reflow_shallow" in backends:
        from usvc.nn.mlx.backends.reflow_shallow import ReflowShallowModel
        rs_model = lambda: ReflowShallowModel(out_dims=128, n_units=768, n_spk=10)
        def rs_loss(m, b):
            r = m.forward_loss(b["units"], b["f0"], b["volume"], b["mel"], spk_id=b["spk_id"])
            return r[0] if isinstance(r, tuple) else r
        base = _bench_train_one("reflow_shallow", rs_model, rs_loss, loader_mel_16, 16, 128, None, False, steps=15, warmup=3)
        opt = _bench_train_one("reflow_shallow", rs_model, rs_loss, loader_mel_32, 32, 128, "bfloat16", True, steps=25, warmup=5)
        out["train"]["reflow_shallow"] = {"base_fp32_eager": base, "opt_bf16_compile": opt}
        print("TRAIN reflow_shallow:", out["train"]["reflow_shallow"], flush=True)

    if "rift_dit" in backends:
        from usvc.nn.mlx.backends.rift_dit import RIFTDiTModel
        rd_model = lambda: RIFTDiTModel(num_speaker=10, cvec_dim=768, n_mel_channels=128)
        def rd_loss(m, b):
            x1 = b["mel"]
            B = x1.shape[0]
            x0 = mx.random.normal(x1.shape, dtype=x1.dtype)
            t = mx.random.uniform(shape=(B,), dtype=x1.dtype)
            xt = (1.0 - t[:, None, None]) * x0 + t[:, None, None] * x1
            v_pred = m.transformer(xt, b["spk_id"], b["f0"], b["volume"], b["units"], t)
            return mx.mean((v_pred - (x1 - x0)) ** 2)
        base = _bench_train_one("rift_dit", rd_model, rd_loss, loader_mel_16, 16, 128, None, False, steps=12, warmup=3)
        opt = _bench_train_one("rift_dit", rd_model, rd_loss, loader_mel_16, 16, 128, "bfloat16", True, steps=20, warmup=5)
        out["train"]["rift_dit"] = {"base_fp32_eager": base, "opt_bf16_compile": opt}
        print("TRAIN rift_dit      :", out["train"]["rift_dit"], flush=True)

    if "diffusion" in backends:
        from usvc.nn.mlx.backends.diffusion import DiffusionModel
        df_model = lambda: DiffusionModel(n_units=768, n_spk=10, out_dims=128)
        def df_loss(m, b):
            loss, _ = m.forward(b["units"], b["f0"], b["volume"], b["spk_id"], b["mel"])
            return loss
        base = _bench_train_one("diffusion", df_model, df_loss, loader_mel_16, 16, 128, None, False, steps=12, warmup=3)
        opt = _bench_train_one("diffusion", df_model, df_loss, loader_mel_32, 32, 128, "bfloat16", True, steps=20, warmup=5)
        out["train"]["diffusion"] = {"base_fp32_eager": base, "opt_bf16_compile": opt}
        print("TRAIN diffusion     :", out["train"]["diffusion"], flush=True)

    if "ddsp6" in backends:
        from usvc.nn.mlx.backends.ddsp6 import DDSP6Model
        dd_model = lambda: DDSP6Model(n_units=768, n_spk=10, sampling_rate=44100, block_size=512, use_pitch_aug=False)
        def dd_loss(m, b):
            loss, _ = m.forward(b["units"], b["f0"], b["volume"], b["spk_id"], b["mel"])
            return loss
        base = _bench_train_one("ddsp6", dd_model, dd_loss, loader_mel_16, 16, 128, None, False, steps=12, warmup=3)
        opt = _bench_train_one("ddsp6", dd_model, dd_loss, loader_mel_16, 16, 128, "bfloat16", True, steps=20, warmup=5)
        out["train"]["ddsp6"] = {"base_fp32_eager": base, "opt_bf16_compile": opt}
        print("TRAIN ddsp6         :", out["train"]["ddsp6"], flush=True)

    if "sovits" in backends:
        from usvc.nn.mlx.backends.sovits import SoVITSModel, train_forward_sovits
        def sv_model():
            return SoVITSModel(
                spec_channels=1025, segment_size=32, inter_channels=192, hidden_channels=192,
                filter_channels=768, n_heads=2, n_layers=6, kernel_size=3, p_dropout=0.0,
                resblock="1", resblock_kernel_sizes=[3, 7, 11],
                resblock_dilation_sizes=[[1, 3, 5], [1, 3, 5], [1, 3, 5]],
                upsample_rates=[8, 8, 2, 2, 2], upsample_initial_channel=512,
                upsample_kernel_sizes=[16, 16, 4, 4, 4], gin_channels=256, ssl_dim=768,
                n_speakers=10, sampling_rate=44100,
            )
        def sv_loss(m, b):
            res = train_forward_sovits(m, b["units"], b["f0"], b["spec"], b["wav"], b["spk_id"], segment_size=32)
            kl = _kl_loss(res["z_p"], res["logs_q"], res["m_p"], res["logs_p"], res["z_mask"])
            B = b["wav"].shape[0]
            seg_wav = 32 * 512
            idx = res["ids_slice"][:, None] * 512 + mx.arange(seg_wav)[None, :]
            y_gt = mx.take_along_axis(b["wav"], idx, axis=1)[..., None]
            l1 = mx.mean(mx.abs(res["wave_gen"].astype(mx.float32) - y_gt.astype(mx.float32)))
            return kl + 45.0 * l1
        base = _bench_train_one("sovits", sv_model, sv_loss, loader_wav_8, 8, 64, None, False, steps=10, warmup=2)
        opt = _bench_train_one("sovits", sv_model, sv_loss, loader_wav_8, 8, 64, "bfloat16", True, steps=15, warmup=3)
        out["train"]["sovits"] = {"base_fp32_eager": base, "opt_bf16_compile": opt}
        print("TRAIN sovits        :", out["train"]["sovits"], flush=True)

    if "rvc" in backends:
        from usvc.nn.mlx.backends.rvc import RVCModel, f0_to_coarse
        def rv2_model():
            return RVCModel(
                n_units=768, inter_channels=192, hidden_channels=192, filter_channels=768,
                n_heads=2, n_layers=6, kernel_size=3, gin_channels=256, sr=48000,
            )
        def rv2_loss(m, b):
            p = f0_to_coarse(b["f0"]).astype(mx.int32)
            res = m.forward_train(b["units"], p, b["f0"], b["spec"], b["wav"], b["spk_id"])
            kl = _kl_loss(res["z_p"], res["logs_q"], res["m_p"], res["logs_p"], res["z_mask"])
            seg_wav = res["wave_gen"].shape[1]
            idx = res["ids_slice"][:, None] * 480 + mx.arange(seg_wav)[None, :]
            idx = mx.minimum(idx, b["wav"].shape[1] - 1)
            y_gt = mx.take_along_axis(b["wav"], idx, axis=1)[..., None]
            l1 = mx.mean(mx.abs(res["wave_gen"].astype(mx.float32) - y_gt.astype(mx.float32)))
            return kl + 45.0 * l1
        base = _bench_train_one("rvc", rv2_model, rv2_loss, loader_wav_8, 8, 64, None, False, steps=10, warmup=2, hop=480, sr=48000)
        opt = _bench_train_one("rvc", rv2_model, rv2_loss, loader_wav_8, 8, 64, "bfloat16", True, steps=15, warmup=3, hop=480, sr=48000)
        out["train"]["rvc"] = {"base_fp32_eager": base, "opt_bf16_compile": opt}
        print("TRAIN rvc           :", out["train"]["rvc"], flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print("SAVED:", out_path, flush=True)


if __name__ == "__main__":
    main()

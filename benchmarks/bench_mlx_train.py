"""MLX Phase 2 training benchmark (2T HDD pack + compiled AMP) & inference quality gate."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("USVC_PRETRAINED_DIR", "/Volumes/2T/usvc_work/pretrained")

import mlx.core as mx
import mlx.optimizers as mopt
import numpy as np

from usvc.train.mlx.trainer import MlxTrainer
from usvc.train.mlx.pack_loader import MlxPackDataLoader


def _mel_l2_rel(ref: np.ndarray, test: np.ndarray, sr: int = 44100) -> float:
    from usvc.nn.mlx.mel import MelExtractor

    class _FC:
        kind = "mel"
        params = {"n_fft": 2048, "win_length": 2048, "n_mels": 80, "fmin": 40.0, "fmax": 16000.0, "center": False}

    n = min(len(ref), len(test))
    ext = MelExtractor(_FC(), sr=sr, hop=512)
    m1 = np.array(ext.extract(ref[:n].astype(np.float32)))
    m2 = np.array(ext.extract(test[:n].astype(np.float32)))
    return float(np.linalg.norm(m1 - m2) / (np.linalg.norm(m1) + 1e-8)) * 100.0


def run_infer_quality_gate() -> dict:
    from benchmarks.bench_mlx_phase2 import _build_model_and_inputs
    from usvc.nn.mlx.nsf_hifigan import NSFHiFiGAN

    results = {}
    # 1. Vocoder fp32 vs fp16+compile
    vdir = Path(os.environ["USVC_PRETRAINED_DIR"]) / "nsf_hifigan"
    mx.random.seed(42)
    T = int(3.0 * 44100 / 512)
    mel = mx.random.normal((1, T, 128))
    f0 = mx.full((1, T), 220.0)
    voc32 = NSFHiFiGAN(vdir / "config.json", vdir / "model.ckpt", device="gpu")
    voc32.generator.eval()
    y32 = np.array(voc32.infer(mel, f0)).reshape(-1)
    voc16 = NSFHiFiGAN(vdir / "config.json", vdir / "model.ckpt", device="gpu")
    voc16.generator.eval()
    voc16.generator.set_dtype(mx.float16)
    fn16 = mx.compile(voc16.infer)
    y16 = np.array(fn16(mel.astype(mx.float16), f0)).reshape(-1)
    l2 = _mel_l2_rel(y32, y16, 44100)
    results["vocoder"] = {"mel_l2_pct": round(l2, 3), "nan": bool(np.isnan(y16).any()), "pass": l2 <= 5.0 and not np.isnan(y16).any()}
    print("GATE vocoder:", results["vocoder"], flush=True)

    # 2. sovits & rvc fp32 vs fp16+compile (same weights via seed)
    for be, sr in (("sovits", 44100), ("rvc", 48000)):
        m32, pos32, kw32 = _build_model_and_inputs(be, sr=sr, dur_s=3.0)
        mx.random.seed(77)
        o32 = m32.infer(*pos32, **kw32)
        y32 = np.array(o32[0] if isinstance(o32, (tuple, list)) else o32).reshape(-1)

        m16, pos16, kw16 = _build_model_and_inputs(be, sr=sr, dur_s=3.0)
        m16.set_dtype(mx.float16)
        pos16 = tuple(x.astype(mx.float16) if (isinstance(x, mx.array) and x.dtype == mx.float32 and i == 0) else x for i, x in enumerate(pos16))
        _raw = m16.infer
        fn16 = mx.compile(lambda *a: _raw(*a, **kw16))
        mx.random.seed(77)
        o16 = fn16(*pos16)
        y16 = np.array(o16[0] if isinstance(o16, (tuple, list)) else o16).reshape(-1)
        l2 = _mel_l2_rel(y32, y16, sr=sr)
        results[be] = {"mel_l2_pct": round(l2, 3), "nan": bool(np.isnan(y16).any()), "pass": l2 <= 5.0 and not np.isnan(y16).any()}
        print(f"GATE {be}:", results[be], flush=True)
    return results


def _bench_train_one(name: str, model_fn, loss_fn, batch_gen, bs: int, mf: int, amp_dtype: str | None, compile_step: bool, steps: int = 30, warmup: int = 5):
    mx.random.seed(42)
    m = model_fn()
    opt = mopt.AdamW(learning_rate=1e-4)
    exp_dir = f"/Volumes/2T/usvc_work/tmp/mlx_train_{name}_{amp_dtype or 'fp32'}_{int(compile_step)}"
    trainer = MlxTrainer(m, opt, loss_fn, exp_dir=exp_dir, amp_dtype=amp_dtype, compile_step=compile_step)
    losses = []
    # Warmup
    for i in range(warmup):
        b = next(batch_gen)
        log = trainer.train_step(b, sync_loss=True)
        losses.append(log["loss"])
    # Timed
    t0 = time.perf_counter()
    for i in range(steps):
        b = next(batch_gen)
        sync = (i == steps - 1) or ((i + 1) % 10 == 0)
        log = trainer.train_step(b, sync_loss=sync)
        if sync:
            losses.append(log["loss"])
    mx.eval(trainer._state)
    wall = time.perf_counter() - t0
    ms = wall * 1000.0 / steps
    audio_s_per_step = bs * mf * 512 / 44100.0
    x_rt = audio_s_per_step / (wall / steps)
    nan = any(np.isnan(x) or np.isinf(x) for x in losses)
    return {
        "bs": bs, "mf": mf, "amp": amp_dtype or "fp32", "compile": compile_step,
        "ms_step": round(ms, 2), "x_rt": round(x_rt, 2),
        "loss_start": round(losses[0], 4), "loss_end": round(losses[-1], 4),
        "nan": nan,
    }


def _infinite_loader(loader):
    while True:
        for b in loader:
            yield b


def main():
    out = {"quality_gate": {}, "train": {}}
    out["quality_gate"] = run_infer_quality_gate()

    pack_dir = "/Volumes/2T/usvc_work/data/mlx_ds/mlx_n1500_fp16"

    # 1. reflow_vae on real 2T HDD pack
    from usvc.nn.mlx.backends.reflow_vae import ReflowVAEModel
    def rv_model():
        return ReflowVAEModel(n_units=768, n_spk=10, out_dims=128)
    def rv_loss(m, b):
        r = m.forward_loss(b["units"], b["f0"], b["volume"], b["spk_id"], b["mel"])
        return r[0] if isinstance(r, tuple) else r

    loader16 = _infinite_loader(MlxPackDataLoader(pack_dir, batch_size=16, max_frames=128, prefetch=3))
    base_rv = _bench_train_one("reflow_vae", rv_model, rv_loss, loader16, 16, 128, None, False, steps=20, warmup=3)
    opt_rv16 = _bench_train_one("reflow_vae", rv_model, rv_loss, loader16, 16, 128, "bfloat16", True, steps=30, warmup=5)
    loader32 = _infinite_loader(MlxPackDataLoader(pack_dir, batch_size=32, max_frames=128, prefetch=3))
    opt_rv32 = _bench_train_one("reflow_vae", rv_model, rv_loss, loader32, 32, 128, "bfloat16", True, steps=30, warmup=5)
    out["train"]["reflow_vae"] = {"base_fp32_eager": base_rv, "opt_bf16_compile_b16": opt_rv16, "opt_bf16_compile_b32": opt_rv32}
    print("TRAIN reflow_vae:", out["train"]["reflow_vae"], flush=True)

    # 2. reflow_shallow on real 2T HDD pack
    from usvc.nn.mlx.backends.reflow_shallow import ReflowShallowModel
    def rs_model():
        return ReflowShallowModel(out_dims=128, n_units=768, n_spk=10)
    def rs_loss(m, b):
        r = m.forward_loss(b["units"], b["f0"], b["volume"], b["mel"], spk_id=b["spk_id"])
        return r[0] if isinstance(r, tuple) else r

    base_rs = _bench_train_one("reflow_shallow", rs_model, rs_loss, loader16, 16, 128, None, False, steps=20, warmup=3)
    opt_rs32 = _bench_train_one("reflow_shallow", rs_model, rs_loss, loader32, 32, 128, "bfloat16", True, steps=30, warmup=5)
    out["train"]["reflow_shallow"] = {"base_fp32_eager": base_rs, "opt_bf16_compile_b32": opt_rs32}
    print("TRAIN reflow_shallow:", out["train"]["reflow_shallow"], flush=True)

    # 3. rift_dit (flow-matching loss) on real 2T HDD pack
    from usvc.nn.mlx.backends.rift_dit import RIFTDiTModel
    def rd_model():
        return RIFTDiTModel(num_speaker=10, cvec_dim=768, n_mel_channels=128)
    def rd_loss(m, b):
        x1 = b["mel"]
        B = x1.shape[0]
        x0 = mx.random.normal(x1.shape, dtype=x1.dtype)
        t = mx.random.uniform(shape=(B,), dtype=x1.dtype)
        xt = (1.0 - t[:, None, None]) * x0 + t[:, None, None] * x1
        v_pred = m.transformer(xt, b["spk_id"], b["f0"], b["volume"], b["units"], t)
        return mx.mean((v_pred - (x1 - x0)) ** 2)

    base_rd = _bench_train_one("rift_dit", rd_model, rd_loss, loader16, 16, 128, None, False, steps=15, warmup=3)
    opt_rd16 = _bench_train_one("rift_dit", rd_model, rd_loss, loader16, 16, 128, "bfloat16", True, steps=25, warmup=5)
    out["train"]["rift_dit"] = {"base_fp32_eager": base_rd, "opt_bf16_compile_b16": opt_rd16}
    print("TRAIN rift_dit:", out["train"]["rift_dit"], flush=True)

    out_path = Path("/Users/baicai1145/repos/usvc/benchmarks/results/mlx_v2/train_and_gate.json")
    out_path.write_text(json.dumps(out, indent=2))
    print("SAVED:", out_path, flush=True)


if __name__ == "__main__":
    main()

"""Baseline training measurement for so-vits (real preprocessed features, GAN G/D alternating).

Mirrors `usvc.cli.train.run_training`'s setup (same backend wiring, dataset, dataloader,
precision, TF32/cudnn flags) but adds a per-step timer callback + GPU/VRAM sampling, runs
a fixed step budget, and reports steady-state ms/step and samples/s. Nothing under usvc/
is modified: only public constructors are used.

Usage:
    python benchmarks/baseline_train.py --ds data/m4s_sub8k --steps 400 --batch-size 16
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "benchmarks"))

from baseline_sovits import GpuSampler, RESULTS  # noqa: E402


def build_and_train(ds: str, steps: int, batch_size: int, max_frames: int,
                    precision: str, num_workers: int, warmup: int = 15,
                    config: str = None, exp_dir: str = None, save_ckpt: str = None,
                    backend_opts: dict = None) -> dict:
    import lightning.pytorch as pl
    from lightning.pytorch.callbacks import Callback

    import usvc.train.cli as traincli  # noqa: F401  (import-only: keeps flag setup identical)
    from usvc.backends import get_backend
    from usvc.data.meta import load_meta
    from usvc.train._resolvers import resolve_feature_hashes
    from usvc.train.config import TrainConfig
    from usvc.train.dataset import svc_collate

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    cfg = TrainConfig.from_yaml(config or (REPO / "configs" / "sovits.yaml"))
    cfg.dataset_dir = ds
    cfg.batch_size = batch_size
    cfg.max_frames = max_frames
    cfg.precision = precision
    cfg.num_workers = num_workers
    cfg.max_steps = steps
    cfg.max_epochs = None
    cfg.val_interval = 10**9          # no validation inside the timing window
    cfg.save_interval = 10**9         # no checkpoint mid-run
    cfg.limit_val_batches = 0
    cfg.exp_dir = exp_dir or str(REPO / ".tmp" / "exp_baseline")
    if backend_opts:
        cfg.backend_opts.update(backend_opts)

    backend = get_backend(cfg.backend)()
    meta = load_meta(cfg.dataset_dir)
    want = backend.feature_spec(dict(cfg.backend_opts or {}))
    units_kind = want.units.params.get("kind", "contentvec") if want.units else None
    cfg.feature_hashes = resolve_feature_hashes(meta, want, units_kind)

    ds_train = backend.build_dataset(cfg.dataset_dir, "train", cfg.feature_hashes)
    ds_train.max_frames = cfg.max_frames
    wk = want.units.params.get("kind") if want.units else None
    if wk and getattr(ds_train, "encoder_kind", wk) != wk:
        ds_train.encoder_kind = wk
        ds_train._units_dir = ds_train.dataset_dir / "units" / wk / cfg.feature_hashes.get("units", "")

    from torch.utils.data import DataLoader
    dl = DataLoader(ds_train, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers,
                    persistent_workers=cfg.num_workers > 0, collate_fn=svc_collate,
                    drop_last=True, pin_memory=True)

    module = backend.build_module(cfg)

    class StepTimer(Callback):
        """Per-step wall time + GPU sampling window aligned to real training only
        (the sampler must not include model build / dataloader spawn idle)."""

        def __init__(self):
            self.t0 = None
            self.times = []
            self.t_start = 0.0
            self.sampler = GpuSampler()

        def on_train_start(self, trainer, pl_module):
            self.t_start = time.perf_counter()
            torch.cuda.reset_peak_memory_stats()
            self.sampler.start()

        def on_train_end(self, trainer, pl_module):
            self.gpu = self.sampler.stop()

        def on_train_batch_start(self, trainer, pl_module, *a, **k):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            self.t0 = time.perf_counter()

        def on_train_batch_end(self, trainer, pl_module, *a, **k):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            self.times.append(time.perf_counter() - self.t0)

    timer = StepTimer()
    t_wall = time.perf_counter()
    trainer = pl.Trainer(
        max_epochs=None, max_steps=steps, accelerator="gpu", devices="auto",
        precision=cfg.precision, gradient_clip_val=None,
        callbacks=[timer],
        logger=False, enable_checkpointing=False, enable_progress_bar=False,
        num_sanity_val_steps=0, limit_val_batches=0, check_val_every_n_epoch=None,
        enable_model_summary=False, log_every_n_steps=10**9,
    )
    trainer.fit(module, train_dataloaders=dl)
    wall = time.perf_counter() - t_wall
    gpu = getattr(timer, "gpu", None) or timer.sampler.stop()
    if save_ckpt:  # full Lightning ckpt (weights+optimizers) so usvc-infer can load it
        Path(save_ckpt).parent.mkdir(parents=True, exist_ok=True)
        trainer.save_checkpoint(save_ckpt, weights_only=False)

    times = timer.times[warmup:] if len(timer.times) > warmup else timer.times
    n_par = sum(p.numel() for p in module.parameters())
    res = {
        "dataset": ds, "n_clips": len(meta.audios),
        "audio_h": round(sum(a.duration for a in meta.audios) / 3600, 3),
        "backend": cfg.backend, "batch_size": batch_size, "max_frames": max_frames,
        "precision": cfg.precision,
        "amp_dtype": str(getattr(module, "_autocast_dtype", None) or "bf16-mixed"),
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "tf32_cudnn": torch.backends.cudnn.allow_tf32,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "params_total_m": round(n_par / 1e6, 2),
        "params_generator_m": round(sum(p.numel() for p in module.generator.parameters()) / 1e6, 2) if hasattr(module, "generator") else None,
        "steps_measured": len(times), "warmup_steps_dropped": warmup,
        "global_step": int(trainer.global_step),
        "ms_per_step_median": round(statistics.median(times) * 1000, 2),
        "ms_per_step_mean": round(statistics.mean(times) * 1000, 2),
        "ms_per_step_std": round(statistics.stdev(times) * 1000, 2) if len(times) > 1 else 0.0,
        "ms_per_step_p10": round(sorted(times)[int(0.10 * len(times))] * 1000, 2),
        "ms_per_step_p90": round(sorted(times)[int(0.90 * len(times))] * 1000, 2),
        "segments_per_s": round(batch_size / statistics.mean(times), 2),
        "samples_per_s": round(batch_size * max_frames * meta.hop / statistics.mean(times), 1),
        "audio_realtime_factor": round(batch_size * max_frames * meta.hop / meta.sr / statistics.mean(times), 2),
        "wall_s": round(wall, 1),
        "vram_peak_mb": round(torch.cuda.max_memory_allocated() / 2**20, 0),
        "gpu": gpu,
    }
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-frames", type=int, default=64)
    ap.add_argument("--precision", default="bf16-mixed")
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--warmup", type=int, default=15)
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default="train.json")
    ap.add_argument("--backend-opts", default=None, help="JSON dict merged into cfg.backend_opts")
    ap.add_argument("--save-ckpt", default=None,
                    help="write a real Lightning checkpoint here (needed by the inference bench)")
    a = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    rep = build_and_train(a.ds, a.steps, a.batch_size, a.max_frames, a.precision,
                          a.num_workers, a.warmup, a.config, save_ckpt=a.save_ckpt,
                          backend_opts=json.loads(a.backend_opts) if a.backend_opts else None)
    print(json.dumps(rep, indent=1))
    out = RESULTS / a.out
    if out.exists() and out.stat().st_size:
        try:
            old = json.loads(out.read_text())
        except json.JSONDecodeError:
            old = {}
    else:
        old = {}
    old.update(rep)
    out.write_text(json.dumps(old, indent=1))
    print(f"saved {out}")


if __name__ == "__main__":
    main()

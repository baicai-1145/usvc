"""CPU training smoke + speed harness for all 7 backends.

Runs the REAL backend module + Lightning trainer on CPU with a small step budget,
times steady-state ms/step and x-realtime, checks zero-NaN losses.

Usage:
    CUDA_VISIBLE_DEVICES="" python benchmarks/bench_cpu_train.py --backend sovits --steps 12 [--precision bf16-mixed] [--num-workers 2] [--batch-size 4] [--max-frames 64]
    CUDA_VISIBLE_DEVICES="" python benchmarks/bench_cpu_train.py --all --steps 12
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "benchmarks"))

CFG_DIR = REPO / "configs"
BACKENDS = ("sovits", "rvc", "ddsp6", "diffusion", "rift_dit", "reflow_vae", "reflow_shallow")


def cfg_for(backend: str):
    f = CFG_DIR / f"{backend}.yaml"
    return f if f.exists() else CFG_DIR / "rift_dit_finetune.yaml"


def train_cpu(backend: str, ds: str, steps: int, batch_size: int, max_frames: int,
              precision: str, num_workers: int, warmup: int = 3,
              backend_opts_extra: dict = None, ddp_devices: int = 1) -> dict:
    """Train one backend on CPU and report throughput.

    ddp_devices > 1 switches Lightning to REAL gloo data-parallel: ``devices=N`` with
    ``strategy="ddp"`` spawns N worker processes, each with its own rank shard of the
    dataloader and a true allreduce of gradients — i.e. one effective batch of
    ``batch_size * N``, not N independent replicas. That is what makes the loss curve
    comparable to a single process with the same effective batch size.
    """
    import lightning.pytorch as pl
    from lightning.pytorch.callbacks import Callback
    from torch.utils.data import DataLoader

    from usvc.backends import get_backend
    from usvc.data.meta import load_meta
    from usvc.train._resolvers import resolve_feature_hashes
    from usvc.train.config import TrainConfig
    from usvc.train.dataset import svc_collate

    cfg = TrainConfig.from_yaml(str(cfg_for(backend)))
    cfg.dataset_dir = ds
    cfg.batch_size = batch_size
    cfg.max_frames = max_frames
    cfg.precision = precision
    cfg.num_workers = num_workers
    cfg.max_steps = steps
    cfg.max_epochs = None
    cfg.val_interval = 10**9
    cfg.save_interval = 10**9
    cfg.limit_val_batches = 0
    cfg.exp_dir = str(REPO / ".tmp" / f"exp_cpu_{backend}")
    if backend_opts_extra:
        cfg.backend_opts.update(backend_opts_extra)

    b = get_backend(cfg.backend)()
    meta = load_meta(cfg.dataset_dir)
    want = b.feature_spec(dict(cfg.backend_opts or {}))
    uk = want.units.params.get("kind", "contentvec") if want.units else None
    cfg.feature_hashes = resolve_feature_hashes(meta, want, uk)

    dtr = b.build_dataset(cfg.dataset_dir, "train", cfg.feature_hashes)
    dtr.max_frames = cfg.max_frames
    wk = want.units.params.get("kind") if want.units else None
    if wk and getattr(dtr, "encoder_kind", wk) != wk:
        dtr.encoder_kind = wk
        dtr._units_dir = dtr.dataset_dir / "units" / wk / cfg.feature_hashes.get("units", "")

    dl = DataLoader(dtr, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers,
                    persistent_workers=cfg.num_workers > 0, collate_fn=svc_collate,
                    drop_last=True, pin_memory=False)
    module = b.build_module(cfg)

    class StepTimer(Callback):
        def __init__(self):
            self.times, self.t0, self.losses = [], None, []

        def on_train_batch_start(self, trainer, pl_module, *a, **k):
            self.t0 = time.perf_counter()

        def on_train_batch_end(self, trainer, pl_module, *a, **k):
            self.times.append(time.perf_counter() - self.t0)
            try:
                lv = trainer.callback_metrics.get("train/loss_g") or trainer.callback_metrics.get("train/loss")
                if lv is not None:
                    self.losses.append(float(lv))
            except Exception:
                pass

    timer = StepTimer()
    _ddp = int(ddp_devices or 1)
    trainer = pl.Trainer(
        max_epochs=None, max_steps=steps, accelerator="cpu",
        devices=_ddp if _ddp > 1 else "auto",
        # GAN backends (sovits/rvc) never touch the discriminator in the generator's
        # backward and vice versa -> DDP must tolerate unused params, else Lightning
        # raises _rebuild_buckets INTERNAL ASSERT (reproduced on sovits).
        strategy=("ddp_find_unused_parameters_true" if _ddp > 1 else "auto"),
        # distributed sampler MUST be on for DDP: it shards the dataset so each rank
        # processes a distinct 1/N slice (true data parallelism). Leaving it off makes
        # every rank iterate the full dataset — duplicated work plus sync = 2x slower
        # (measured 1910 ms/step before the fix).
        use_distributed_sampler=True,
        precision=cfg.precision,
        callbacks=[timer], logger=False, enable_checkpointing=False,
        enable_progress_bar=False, num_sanity_val_steps=0, limit_val_batches=0,
        check_val_every_n_epoch=None, enable_model_summary=False, log_every_n_steps=10**9,
    )
    t_wall = time.perf_counter()
    trainer.fit(module, train_dataloaders=dl)
    wall = time.perf_counter() - t_wall

    times = timer.times[warmup:] or timer.times
    import math
    nan_free = all(math.isfinite(l) for l in timer.losses) if timer.losses else None
    hop = meta.hop
    mean = statistics.mean(times)
    return {
        "backend": backend, "precision": precision, "batch_size": batch_size,
        "max_frames": max_frames, "num_workers": num_workers,
        "global_step": int(trainer.global_step),
        "ms_per_step_median": round(statistics.median(times) * 1000, 1),
        "ms_per_step_mean": round(mean * 1000, 1),
        "x_realtime": round(batch_size * max_frames * hop / meta.sr / mean, 4),
        "losses_nan_free": nan_free,
        "losses": [round(l, 3) for l in timer.losses[:8]],
        "wall_s": round(wall, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--ds", default="data/cpu_sub400")
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-frames", type=int, default=64)
    ap.add_argument("--precision", default="32-true")
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    backends = BACKENDS if args.all else [args.backend]
    results = {}
    for b in backends:
        try:
            r = train_cpu(b, args.ds, args.steps, args.batch_size, args.max_frames,
                          args.precision, args.num_workers)
            results[b] = r
            print(f"[OK] {b:<15} {r['ms_per_step_median']:>9.1f} ms/step  x{r['x_realtime']:.4f}  nan_free={r['losses_nan_free']}", flush=True)
        except Exception as e:
            results[b] = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
            print(f"[FAIL] {b:<13} {type(e).__name__}: {str(e)[:200]}", flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(results, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()

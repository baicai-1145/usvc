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


def _make_local_sync():
    """Local-SGD callback factory (Lightning import kept local to this module's helpers).

    Averages parameters across gloo ranks every ``every`` steps using ONE bucketed
    all_reduce over the module's trainable parameters. Measured collective cost on this
    machine is 15-143 ms for 8-40 MB payloads, so ``every=1`` (mini-batch SGD, DDP
    semantics) stays cheap, while ``every>1`` gives Local-SGD.

    Why not Lightning ``strategy="ddp"``: it costs 1.7x (reflow_vae) to 6.9x (sovits)
    throughput on CPU, because it rebuilds gradient buckets / barriers / broadcasts every
    step, and GAN backends force ``find_unused_parameters=True`` which rebuilds buckets
    EVERY step (measured sovits 37 s/step). A single flat bucket avoids all of that.
    """
    from lightning.pytorch.callbacks import Callback

    class _LocalSync(Callback):
        def __init__(self, every: int = 1):
            super().__init__()
            self.every = max(1, int(every))
            self._buf = None
            self.synced = 0

        def on_train_batch_end(self, trainer, pl_module, *a, **k):
            import torch
            import torch.distributed as dist
            if not dist.is_initialized():
                return
            if (trainer.global_step + 1) % self.every != 0:
                return
            ps = [p for p in pl_module.parameters() if p.requires_grad]
            if not ps:
                return
            n = sum(p.numel() for p in ps)
            if self._buf is None or self._buf.numel() != n:
                self._buf = torch.zeros(n, dtype=torch.float32)
            with torch.no_grad():
                off = 0
                for p in ps:
                    m = p.numel()
                    self._buf[off:off + m].copy_(p.detach().reshape(-1).float())
                    off += m
                dist.all_reduce(self._buf, op=dist.ReduceOp.SUM)
                self._buf /= dist.get_world_size()
                off = 0
                for p in ps:
                    m = p.numel()
                    p.copy_(self._buf[off:off + m].view_as(p).to(p.dtype))
                    off += m
            self.synced += 1

    return _LocalSync


def train_cpu(backend: str, ds: str, steps: int, batch_size: int, max_frames: int,
              precision: str, num_workers: int, warmup: int = 3,
              backend_opts_extra: dict = None, ddp_devices: int = 1,
              local_sgd_every: int = 0, served_batch_size: int = 0) -> dict:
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
    # speaker embedding sizing: datasets with more speakers than the config default
    # would crash the embedding lookup; size to the dataset (mirrors what a real
    # finetune config does by hand).
    try:
        n_spk = len(getattr(load_meta(cfg.dataset_dir), "speakers", []) or [])
        if n_spk and int(cfg.backend_opts.get("num_speaker", 1)) < n_spk:
            cfg.backend_opts["num_speaker"] = n_spk
    except Exception:
        pass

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

    if local_sgd_every:
        # each rank consumes a DISTINCT shard (true data parallelism), then our callback
        # averages parameters every `local_sgd_every` steps.
        import torch.distributed as dist
        from torch.utils.data import DistributedSampler
        sampler = DistributedSampler(dtr, num_replicas=dist.get_world_size(),
                                     rank=dist.get_rank(), shuffle=True, drop_last=True)
    else:
        sampler = None
    dl = DataLoader(dtr, batch_size=cfg.batch_size, shuffle=sampler is None,
                    sampler=sampler, num_workers=cfg.num_workers,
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
    cbs = [timer]
    if local_sgd_every:
        cbs.append(_make_local_sync()(local_sgd_every))
    _ddp = 1 if local_sgd_every else int(ddp_devices or 1)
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
        callbacks=cbs, logger=False, enable_checkpointing=False,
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
        "local_sgd_every": local_sgd_every, "served_batch_size": served_batch_size or batch_size,
        "global_step": int(trainer.global_step),
        "ms_per_step_median": round(statistics.median(times) * 1000, 1),
        "ms_per_step_mean": round(mean * 1000, 1),
        "x_realtime": round((served_batch_size or batch_size) * max_frames * hop
                            / meta.sr / mean, 4),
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

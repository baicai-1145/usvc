"""torch.profiler capture of a few sovits training steps at a given batch config.

Writes chrome trace + prints a kernel-time table aggregated by aten op, split by
CPU wall time vs GPU busy time per step to quantify launch gaps.

Usage: python benchmarks/profile_train_step.py --batch-size 32 --max-frames 64 --steps 6
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-frames", type=int, default=64)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--warmup", type=int, default=4)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--trace", default=".tmp/trainopt/trace_step.json.gz")
    ap.add_argument("--graph", action="store_true")
    a = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    import lightning.pytorch as pl
    from lightning.pytorch.callbacks import Callback
    from torch.utils.data import DataLoader

    from usvc.backends import get_backend
    from usvc.data.meta import load_meta
    from usvc.train._resolvers import resolve_feature_hashes
    from usvc.train.config import TrainConfig
    from usvc.train.dataset import svc_collate

    cfg = TrainConfig.from_yaml(REPO / "configs" / "sovits.yaml")
    cfg.dataset_dir = __import__("os").environ.get("DS", "data/m4s_packed")
    cfg.batch_size = a.batch_size
    cfg.max_frames = a.max_frames
    cfg.num_workers = a.num_workers
    cfg.max_steps = a.warmup + a.steps + 2
    cfg.val_interval = 10**9
    cfg.save_interval = 10**9
    cfg.limit_val_batches = 0
    cfg.exp_dir = str(REPO / ".tmp" / "exp_profile")
    if a.graph:
        cfg.backend_opts["cuda_graph_step"] = True

    backend = get_backend(cfg.backend)()
    meta = load_meta(cfg.dataset_dir)
    want = backend.feature_spec(dict(cfg.backend_opts or {}))
    cfg.feature_hashes = resolve_feature_hashes(meta, want, "contentvec")
    ds_train = backend.build_dataset(cfg.dataset_dir, "train", cfg.feature_hashes)
    ds_train.max_frames = cfg.max_frames
    dl = DataLoader(ds_train, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers,
                    persistent_workers=True, collate_fn=svc_collate, drop_last=True, pin_memory=True)
    module = backend.build_module(cfg)

    prof_holder = {}

    class Prof(Callback):
        def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
            if batch_idx == a.warmup:
                torch.cuda.synchronize()
                prof = torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                    record_shapes=False, with_stack=False)
                prof.__enter__()
                prof_holder["p"] = prof
            self.t0 = time.perf_counter()

        def on_train_batch_end(self, trainer, pl_module, *args, **kw):
            torch.cuda.synchronize()
            self.dt = time.perf_counter() - self.t0
            print(f"step wall {self.dt*1000:.1f} ms")
            if "p" in prof_holder:
                self.n_prof = getattr(self, "n_prof", 0) + 1
                if self.n_prof >= a.steps:
                    prof_holder["p"].__exit__(None, None, None)
                    raise SystemExit(0)

    trainer = pl.Trainer(max_steps=cfg.max_steps, accelerator="gpu", devices="auto",
                         precision=cfg.precision, gradient_clip_val=None, callbacks=[Prof()],
                         logger=False, enable_checkpointing=False, enable_progress_bar=False,
                         num_sanity_val_steps=0, limit_val_batches=0, check_val_every_n_epoch=None,
                         enable_model_summary=False, log_every_n_steps=10**9)
    try:
        trainer.fit(module, train_dataloaders=dl)
    except SystemExit:
        pass
    prof = prof_holder.get("p")
    if prof is None:
        print("no profile captured"); return
    Path(a.trace).parent.mkdir(parents=True, exist_ok=True)
    prof.export_chrome_trace(a.trace)
    evts = prof.key_averages()
    rows = sorted(evts, key=lambda e: -e.self_device_time_total)[:30]
    out = []
    print(f"\n{'op':60s} {'calls':>6s} {'gpu_us_tot':>11s} {'gpu_us/call':>11s} {'cpu_us/call':>11s}")
    for e in rows:
        if e.self_device_time_total <= 0:
            continue
        print(f"{e.key[:60]:60s} {e.count:6d} {e.self_device_time_total:11.0f} "
              f"{e.self_device_time_total/max(e.count,1):11.1f} {e.self_cpu_time_total/max(e.count,1):11.1f}")
        out.append({"op": e.key, "calls": e.count, "gpu_us": e.self_device_time_total,
                    "cpu_us": e.self_cpu_time_total})
    tot_gpu = sum(e.self_device_time_total for e in evts)
    print(f"\ntotal GPU kernel time over profiled window: {tot_gpu/1000:.1f} ms")
    (Path(a.trace).with_suffix(".summary.json")).write_text(json.dumps(out, indent=1))
    print(f"trace: {a.trace}")


if __name__ == "__main__":
    main()

"""RVC training sweep driver: batch x frames x {eager, graph} measured through the
real lightning training path (baseline_backends.train_backend). Each config runs in
this process sequentially, serialized; results append into benchmarks/results/rvc_sweep.json.

Usage:
  python benchmarks/sweep_rvc_train.py --configs b16f64,b32f64,b48f64 --modes eager,graph --steps 50
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "benchmarks"))

RESULTS = REPO / "benchmarks" / "results"
OUT = RESULTS / "rvc_sweep.json"


def run_one(batch: int, frames: int, graph: bool, steps: int, ds: str) -> dict:
    import torch

    import lightning.pytorch as pl
    from lightning.pytorch.callbacks import Callback
    from torch.utils.data import DataLoader

    from baseline_sovits import GpuSampler  # noqa: E402
    from usvc.backends import get_backend
    from usvc.data.meta import load_meta
    from usvc.train._resolvers import resolve_feature_hashes
    from usvc.train.config import TrainConfig
    from usvc.train.dataset import svc_collate

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    cfg = TrainConfig.from_yaml(str(REPO / "configs" / "rvc.yaml"))
    cfg.dataset_dir = ds
    cfg.batch_size = batch
    cfg.max_frames = frames
    cfg.num_workers = 4
    cfg.max_steps = steps
    cfg.max_epochs = None
    cfg.val_interval = 10**9
    cfg.save_interval = 10**9
    cfg.limit_val_batches = 0
    cfg.exp_dir = str(REPO / ".tmp" / "exp_rvc_sweep")
    if graph:
        cfg.backend_opts["cuda_graph_step"] = True
    if os.environ.get("RVC_CHANNELS_LAST_DISC"):
        cfg.backend_opts["channels_last_disc"] = True

    b = get_backend(cfg.backend)()
    meta = load_meta(cfg.dataset_dir)
    want = b.feature_spec(dict(cfg.backend_opts or {}))
    uk = want.units.params.get("kind", "contentvec") if want.units else None
    cfg.feature_hashes = resolve_feature_hashes(meta, want, uk)

    dtr = b.build_dataset(cfg.dataset_dir, "train", cfg.feature_hashes)
    dtr.max_frames = cfg.max_frames
    dl = DataLoader(dtr, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers,
                    persistent_workers=True, collate_fn=svc_collate, drop_last=True, pin_memory=True)
    module = b.build_module(cfg)

    import statistics
    import time

    class StepTimer(Callback):
        def __init__(self):
            self.times, self.t0 = [], None
            self.sampler = GpuSampler(RESULTS / f"gpu_rvc_b{batch}f{frames}_{'g' if graph else 'e'}.csv")

        def on_train_start(self, trainer, pl_module):
            torch.cuda.reset_peak_memory_stats()
            self.sampler.start()

        def on_train_batch_start(self, trainer, pl_module, *a, **k):
            torch.cuda.synchronize()
            self.t0 = time.perf_counter()

        def on_train_batch_end(self, trainer, pl_module, *a, **k):
            torch.cuda.synchronize()
            self.times.append(time.perf_counter() - self.t0)

        def on_train_end(self, trainer, pl_module):
            self.gpu = self.sampler.stop()

    timer = StepTimer()
    trainer = pl.Trainer(
        max_epochs=None, max_steps=steps, accelerator="gpu", devices="auto",
        precision=cfg.precision,
        callbacks=[timer], logger=False, enable_checkpointing=False,
        enable_progress_bar=False, num_sanity_val_steps=0, limit_val_batches=0,
        check_val_every_n_epoch=None, enable_model_summary=False, log_every_n_steps=10**9,
    )
    import time as _time
    t0 = _time.perf_counter()
    try:
        trainer.fit(module, train_dataloaders=dl)
    except torch.cuda.OutOfMemoryError as e:
        return {"batch": batch, "frames": frames, "graph": graph, "oom": True, "error": str(e)[:200]}
    wall = _time.perf_counter() - t0

    warmup = 15
    times = timer.times[warmup:] or timer.times
    if not times:
        return {"batch": batch, "frames": frames, "graph": graph, "oom": True, "error": "no steps completed"}
    mean = statistics.mean(times)
    hop = meta.hop
    gpu = getattr(timer, "gpu", {}) or {}
    return {
        "batch": batch, "frames": frames, "graph": graph,
        "ms_per_step_median": round(statistics.median(times) * 1000, 2),
        "ms_per_step_mean": round(mean * 1000, 2),
        "ms_per_step_std": round(statistics.stdev(times) * 1000, 2) if len(times) > 1 else 0.0,
        "step_per_s": round(1.0 / mean, 3),
        "samples_per_s": round(cfg.batch_size * cfg.max_frames * hop / mean, 1),
        "vram_peak_mb": round(torch.cuda.max_memory_allocated() / 2**20, 0),
        "vram_nvsmi_peak_mb": gpu.get("mem_used_mb_max"),
        "vram_pct": round(100 * (gpu.get("mem_used_mb_max") or 0) / 11888, 1),
        "gpu_util_mean": gpu.get("gpu_util_mean"),
        "gpu_util_p95": gpu.get("gpu_util_p95"),
        "steps_measured": len(times),
        "wall_s": round(wall, 1),
        "graph_active": bool(getattr(module, "_grapher", None) is not None),
        "graph_failed": bool(getattr(module, "_graph_failed", False)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default="b16f64,b32f64,b48f64")
    ap.add_argument("--modes", default="eager,graph")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--ds", default="data/m4s_packed")
    ap.add_argument("--one", default=None, help="internal: run exactly one config in-process")
    a = ap.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    if a.one:
        # child-process entry: one config, clean allocator state, write per-config json
        batch, frames, mode = a.one.split("f")[0][1:], int(a.one.split("f")[1].split("-")[0]), a.one.split("-")[1]
        graph = mode == "graph"
        r = run_one(int(batch), frames, graph, a.steps, a.ds)
        r["tag"] = a.one
        child = RESULTS / f"rvc_sweep_{a.one}.json"
        child.write_text(json.dumps(r, indent=1))
        print(json.dumps({k: v for k, v in r.items() if k != "error"}), flush=True)
        return

    import subprocess
    for spec in a.configs.split(","):
        for mode in a.modes.split(","):
            batch, frames = int(spec.split("f")[0][1:]), int(spec.split("f")[1])
            tag = f"b{batch}f{frames}-{mode}"
            print(f"=== {tag} ===", flush=True)
            child = RESULTS / f"rvc_sweep_{tag}.json"
            if child.exists():
                child.unlink()
            # one config per process: CUDA graph private pools never release,
            # sequential in-process runs would contaminate memory measurements
            proc = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--one", tag,
                 "--steps", str(a.steps), "--ds", a.ds],
                capture_output=True, text=True, timeout=1200)
            if child.exists():
                r = json.loads(child.read_text())
            else:
                tail = (proc.stdout + proc.stderr)[-400:]
                r = {"batch": batch, "frames": frames, "graph": mode == "graph",
                     "error": f"child rc={proc.returncode}: {tail}"}
            r["tag"] = tag
            runs = json.loads(OUT.read_text()) if OUT.exists() else []
            runs = [x for x in runs if x.get("tag") != tag]
            runs.append(r)
            OUT.write_text(json.dumps(runs, indent=1))
            print(json.dumps({k: v for k, v in r.items() if k != "error"}), flush=True)
    print("done")


if __name__ == "__main__":
    main()

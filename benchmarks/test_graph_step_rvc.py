"""Standalone CUDA-graph step test for RVC: capture the real RVCModule step, verify
it replays correctly (losses evolve, weights change) and time replay vs eager.
Loads REAL batches from data/m4s_packed — shapes/padding are production-faithful.

Usage: python benchmarks/test_graph_step_rvc.py [--batch 16] [--frames 64] [--steps 30] [--eager-compare]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import torch

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True


def make_module():
    from usvc.backends.rvc.module import RVCModule
    from usvc.train.config import TrainConfig
    cfg = TrainConfig.from_yaml(REPO / "configs" / "rvc.yaml")
    cfg.grad_clip = None
    torch.manual_seed(42)
    m = RVCModule(cfg).cuda()
    m.train()
    return m


def make_opts(module):
    kw = dict(lr=2e-4, betas=(0.8, 0.99), weight_decay=0.0, fused=True, capturable=True)
    return (torch.optim.AdamW(module.generator.parameters(), **kw),
            torch.optim.AdamW(module.discriminator.parameters(), **kw))


def real_batches(batch_size, max_frames, n):
    from torch.utils.data import DataLoader

    from usvc.backends import get_backend
    from usvc.data.meta import load_meta
    from usvc.train._resolvers import resolve_feature_hashes
    from usvc.train.config import TrainConfig
    from usvc.train.dataset import svc_collate

    cfg = TrainConfig.from_yaml(REPO / "configs" / "rvc.yaml")
    cfg.dataset_dir = "data/m4s_packed"
    backend = get_backend("rvc")()
    meta = load_meta(cfg.dataset_dir)
    want = backend.feature_spec(dict(cfg.backend_opts or {}))
    uk = want.units.params.get("kind", "contentvec") if want.units else None
    cfg.feature_hashes = resolve_feature_hashes(meta, want, uk)
    dtr = backend.build_dataset(cfg.dataset_dir, "train", cfg.feature_hashes)
    dtr.max_frames = max_frames
    dl = DataLoader(dtr, batch_size=batch_size, shuffle=True, num_workers=2,
                    collate_fn=svc_collate, drop_last=True, pin_memory=True)
    batches = []
    it = iter(dl)
    while len(batches) < n:
        try:
            b = next(it)
        except StopIteration:
            it = iter(dl); b = next(it)
        batches.append(type(b)(**{f: (getattr(b, f).cuda(non_blocking=True) if torch.is_tensor(getattr(b, f, None)) else getattr(b, f, None))
                                 for f in b.__dataclass_fields__}))
    return batches


def eager_step(module, og, od, b):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = module.forward_generator(b)
        ld, _ = module.discriminator_loss(b, out)
        od.zero_grad(); ld.backward(); od.step()
        lg, _ = module.generator_loss(b, out)
        og.zero_grad(); lg.backward(); og.step()
    return lg, ld


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--frames", type=int, default=64)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--eager-compare", action="store_true")
    ap.add_argument("--num-batches", type=int, default=40)
    a = ap.parse_args()

    from usvc.train.cuda_graph import GANStepGrapher

    print(f"loading real batches b{a.batch}/f{a.frames} ...", flush=True)
    batches = real_batches(a.batch, a.frames, a.num_batches)
    shapes = {f: tuple(getattr(batches[0], f).shape) if torch.is_tensor(getattr(batches[0], f, None)) else None
              for f in batches[0].__dataclass_fields__}
    print("shapes:", shapes)

    module = make_module()
    module._defer_items = True
    og, od = make_opts(module)
    module.optimizers = lambda use_pl_optimizer=True: [og, od]

    grapher = GANStepGrapher(module)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        ok = grapher.try_capture(batches[0])
    print(f"capture: {ok} ({time.perf_counter()-t0:.1f}s)")
    if not ok:
        sys.exit(1)

    torch.cuda.synchronize()
    times = []
    lg_hist, ld_hist = [], []
    for i in range(a.steps):
        b2 = batches[i % len(batches)]
        torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss_d, sub_d, loss_g, sub_g = grapher.step(b2)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        lg_hist.append(loss_g.item()); ld_hist.append(loss_d.item())
    print(f"replay ms/step: median {sorted(times)[len(times)//2]*1000:.1f} mean {sum(times)/len(times)*1000:.1f}")
    print(f"loss_g first3 {lg_hist[:3]} last3 {lg_hist[-3:]}")
    print(f"loss_d first3 {ld_hist[:3]} last3 {ld_hist[-3:]}")
    print(f"peak VRAM MB: {torch.cuda.max_memory_allocated()/2**20:.0f}")

    if a.eager_compare:
        del grapher, module, og, od
        torch.cuda.empty_cache()
        module2 = make_module()
        module2._defer_items = True
        og2, od2 = make_opts(module2)
        for i in range(5):  # warmup
            eager_step(module2, og2, od2, batches[i])
        times2 = []
        torch.cuda.reset_peak_memory_stats()
        for i in range(a.steps):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            eager_step(module2, og2, od2, batches[(i + 5) % len(batches)])
            torch.cuda.synchronize()
            times2.append(time.perf_counter() - t0)
        print(f"eager  ms/step: median {sorted(times2)[len(times2)//2]*1000:.1f} mean {sum(times2)/len(times2)*1000:.1f}")
        print(f"eager peak VRAM MB: {torch.cuda.max_memory_allocated()/2**20:.0f}")


if __name__ == "__main__":
    main()

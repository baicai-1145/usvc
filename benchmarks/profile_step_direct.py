"""Direct (non-lightning) torch.profiler capture of eager sovits training steps at the
full-batch config. Prints per-op GPU time table split into conv / elementwise / fft /
gemm / other families, plus GPU-busy vs wall per step.

Usage: python benchmarks/profile_step_direct.py --batch 72 --frames 64 --steps 6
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

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=72)
    ap.add_argument("--frames", type=int, default=64)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--warmup", type=int, default=4)
    ap.add_argument("--trace", default=".tmp/trainopt/trace_direct.json.gz")
    ap.add_argument("--real-data", action="store_true", help="use packed dataset batches instead of synthetic")
    a = ap.parse_args()

    from usvc.backends.sovits.module import SoVITSModule
    from usvc.train.config import TrainConfig

    cfg = TrainConfig(backend="sovits")
    cfg.backend_opts = dict(n_units=768, spec_channels=1025, gin_channels=768, vol_embedding=True,
                            num_speaker=1, segment_size=20, use_automatic_f0_prediction=True)
    cfg.grad_clip = None
    torch.manual_seed(42)
    m = SoVITSModule(cfg).cuda()
    m.train()
    m._defer_items = True
    og = torch.optim.AdamW(m.generator.parameters(), lr=2e-4, betas=(0.8, 0.99), weight_decay=0.0, fused=True)
    od = torch.optim.AdamW(m.discriminator.parameters(), lr=2e-4, betas=(0.8, 0.99), weight_decay=0.0, fused=True)

    if a.real_data:
        from usvc.backends import get_backend
        from usvc.data.meta import load_meta
        from usvc.train._resolvers import resolve_feature_hashes
        from usvc.train.dataset import svc_collate
        from torch.utils.data import DataLoader
        cfg.dataset_dir = "data/m4s_packed"
        backend = get_backend("sovits")()
        meta = load_meta(cfg.dataset_dir)
        want = backend.feature_spec(dict(cfg.backend_opts))
        cfg.feature_hashes = resolve_feature_hashes(meta, want, "contentvec")
        ds = backend.build_dataset(cfg.dataset_dir, "train", cfg.feature_hashes)
        ds.max_frames = a.frames
        dl = DataLoader(ds, batch_size=a.batch, shuffle=True, num_workers=4,
                        persistent_workers=True, collate_fn=svc_collate, drop_last=True, pin_memory=True)
        it = iter(dl)
        def get_batch():
            nonlocal it
            try:
                b = next(it)
            except StopIteration:
                it = iter(dl); b = next(it)
            import dataclasses
            return dataclasses.replace(b, **{f.name: (v.cuda(non_blocking=True) if torch.is_tensor(v) else v)
                                             for f in dataclasses.fields(b) for v in [getattr(b, f.name)]})
    else:
        from benchmarks.test_graph_step import make_batch
        def get_batch():
            return make_batch(a.batch, a.frames)

    def one_step(batch):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = m.forward_generator(batch)
            ld, _ = m.discriminator_loss(batch, out)
            od.zero_grad(set_to_none=False); ld.backward(); od.step()
            lg, _ = m.generator_loss(batch, out)
            og.zero_grad(set_to_none=False); lg.backward(); og.step()
        return ld, lg

    # reuse ONE batch: data content is irrelevant for kernel-time structure and avoids
    # the multi-batch memory inflation that OOMs the saturated config
    b0 = get_batch()
    for _ in range(a.warmup):
        one_step(b0)
    torch.cuda.synchronize()

    walls = []
    prof = torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        record_shapes=False)
    prof.__enter__()
    for i in range(a.steps):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        one_step(b0)
        torch.cuda.synchronize()
        walls.append(time.perf_counter() - t0)
    prof.__exit__(None, None, None)

    Path(a.trace).parent.mkdir(parents=True, exist_ok=True)
    prof.export_chrome_trace(a.trace)
    evts = prof.key_averages()
    total_gpu = sum(e.self_device_time_total for e in evts if e.self_device_time_total > 0)
    total_wall = sum(walls) * 1e6
    n = len(walls)
    print(f"\nsteps: {n}, wall/step {total_wall/n/1000:.1f} ms, gpu busy/step {total_gpu/n/1000:.1f} ms "
          f"=> occupancy of wall: {total_gpu/total_wall*100:.0f}%")
    fams = {}
    def fam(key):
        k = key.lower()
        if "fft" in k or "stft" in k or "cufft" in k: return "fft"
        if "conv" in k or "cudnn" in k or "xmma" in k or "cutlass" in k: return "conv/gemm-cudnn"
        if "gemm" in k or "sgemm" in k or "matmul" in k or "nvjet" in k or "splitk" in k: return "gemm"
        if "elementwise" in k or "vectorized" in k or "reduce" in k or "copy" in k or "cat" in k or "fill" in k: return "elementwise/copy/reduce"
        if "adamw" in k: return "optimizer"
        return "other"
    rows = sorted((e for e in evts if e.self_device_time_total > 0), key=lambda e: -e.self_device_time_total)
    table = []
    for e in rows:
        f = fam(e.key)
        fams.setdefault(f, [0, 0])
        fams[f][0] += e.self_device_time_total; fams[f][1] += e.count
    print(f"\n{'family':28s} {'gpu_us/step':>11s} {'share':>6s}")
    for f, (t, c) in sorted(fams.items(), key=lambda kv: -kv[1][0]):
        print(f"{f:28s} {t/n:11.0f} {t/total_gpu*100:5.1f}%")
    print(f"\n{'top kernels':70s} {'calls':>6s} {'us/step':>9s}")
    for e in rows[:25]:
        print(f"{e.key[:70]:70s} {e.count:6d} {e.self_device_time_total/n:9.0f}")
        table.append({"op": e.key, "calls": e.count, "gpu_us_per_step": e.self_device_time_total / n})
    (Path(a.trace).with_suffix(".summary.json")).write_text(json.dumps({
        "wall_ms_per_step": total_wall / n / 1000, "gpu_us_per_step": total_gpu / n,
        "occupancy": total_gpu / total_wall, "families": {k: v[0] / n for k, v in fams.items()},
        "top": table}, indent=1))
    print(f"\ntrace: {a.trace}")


if __name__ == "__main__":
    main()

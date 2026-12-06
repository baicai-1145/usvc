"""task-21 measurement phase 2: per-shape attribution of conv time in a real training step.

Uses torch.profiler record_shapes=True; walks aten::convNd CPU events and their linked CUDA
kernel time, buckets by input shape. Output: exact ms/step per conv shape class
(disc-S grouped conv1d, disc-P conv2d, generator convs) + transpose attribution.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import torch

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--frames", type=int, default=128)
    ap.add_argument("--out", default="benchmarks/results/task21_shape_attr.json")
    a = ap.parse_args()

    from usvc.backends.sovits.module import SoVITSModule
    from usvc.train.config import TrainConfig
    from benchmarks.test_graph_step import make_batch

    cfg = TrainConfig(backend="sovits")
    cfg.backend_opts = dict(n_units=768, spec_channels=1025, gin_channels=768, vol_embedding=True,
                            num_speaker=1, segment_size=20, use_automatic_f0_prediction=True)
    cfg.grad_clip = None
    torch.manual_seed(42)
    m = SoVITSModule(cfg).cuda().train()
    m._defer_items = True
    og = torch.optim.AdamW(m.generator.parameters(), lr=2e-4, betas=(0.8, 0.99), weight_decay=0.0,
                           fused=True, capturable=True)
    od = torch.optim.AdamW(m.discriminator.parameters(), lr=2e-4, betas=(0.8, 0.99), weight_decay=0.0,
                           fused=True, capturable=True)
    b0 = make_batch(a.batch, a.frames)

    def one_step(batch):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = m.forward_generator(batch)
            ld, _ = m.discriminator_loss(batch, out)
            od.zero_grad(set_to_none=False); ld.backward(); od.step()
            lg, _ = m.generator_loss(batch, out)
            og.zero_grad(set_to_none=False); lg.backward(); og.step()

    for _ in range(3):
        one_step(b0)
    torch.cuda.synchronize()

    n_prof = 1
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA],
                                record_shapes=True) as prof:
        for _ in range(n_prof):
            one_step(b0)
        torch.cuda.synchronize()

    # bucket conv device-time by input shape of the aten::convNd launch
    shape_time = defaultdict(float)
    shape_calls = defaultdict(float)
    shape_kernels = defaultdict(lambda: defaultdict(float))
    transpose_us = 0.0
    total_us = 0.0

    evts = prof.events()
    # map: for each aten::conv event, sum device time of kernels launched within its cpu span
    cpu_evts = [e for e in evts if e.device_type is not None and str(e.device_type) == "DeviceType.CPU"]
    kern_evts = [e for e in evts if str(e.device_type) == "DeviceType.CUDA" and e.self_device_time_total > 0]
    for k in kern_evts:
        total_us += k.self_device_time_total
        kl = k.name.lower()
        if "nchwtonhwc" in kl or "nhwctonchw" in kl:
            transpose_us += k.self_device_time_total

    conv_cpu = [e for e in cpu_evts if e.key.startswith("aten::conv")]
    spans = sorted((e.time_range.start, e.time_range.end, e.key,
                    str(getattr(e, "input_shapes", ["?"])[:2])) for e in conv_cpu)
    # attribute kernel time to the conv cpu-span covering the kernel start (stream-ordered)
    import bisect
    starts = [s[0] for s in spans]
    for k in kern_evts:
        ts = k.time_range.start
        i = bisect.bisect_right(starts, ts) - 1
        if i < 0:
            continue
        lo, hi, key, shapes = spans[i]
        if ts <= hi + 200:  # small launch-lag tolerance
            shape_time[(key, shapes)] += k.self_device_time_total
            shape_calls[(key, shapes)] += 1 / max(1, len(spans))  # counts scaled later
            shape_kernels[(key, shapes)][k.name[:60]] += k.self_device_time_total
    # rescale calls: count actual conv launches per shape class
    call_cnt = defaultdict(int)
    for e in conv_cpu:
        call_cnt[(e.key, str(getattr(e, "input_shapes", ["?"])[:2]))] += 1
    shape_calls = defaultdict(float, {k: v for k, v in call_cnt.items()})

    rows = sorted(shape_time.items(), key=lambda kv: -kv[1])
    print(f"total device kernel time {total_us/1000:.1f} ms/step | transpose {transpose_us/1000:.1f} ms")
    print(f"{'aten op + input shapes':70s} {'us/step':>9s} {'calls':>6s}")
    for (key, shapes), t in rows[:40]:
        print(f"{(key + ' ' + shapes)[:70]:70s} {t:9.0f} {shape_calls[(key, shapes)]:6.0f}")

    out = {"total_us": total_us, "transpose_us": transpose_us,
           "conv_by_shape": [
               {"op": k, "shapes": s, "us_per_step": t, "calls": shape_calls[(k, s)],
                "kernels": {kn: v for kn, v in sorted(shape_kernels[(k, s)].items(), key=lambda x: -x[1])[:3]}}
               for (k, s), t in rows]}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()

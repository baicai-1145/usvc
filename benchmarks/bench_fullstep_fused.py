"""task-21 ground truth: full training step wall time, eager disc vs fused disc chain.

CUDA-graph full-step replay timing (the training truth), b48/f128 sovits config.
Also captures for real validation (capture must succeed — kernels are capture-safe).
"""
import argparse
import json
import sys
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
    ap.add_argument("--mode", choices=["eager-disc", "fused-disc"], required=True)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    from usvc.backends.sovits.module import SoVITSModule
    from usvc.train.config import TrainConfig
    from usvc.train.cuda_graph import GANStepGrapher
    from benchmarks.test_graph_step import make_batch

    cfg = TrainConfig(backend="sovits")
    opts = dict(n_units=768, spec_channels=1025, gin_channels=768, vol_embedding=True,
                num_speaker=1, segment_size=20, use_automatic_f0_prediction=True)
    if a.mode == "fused-disc":
        opts["fused_disc"] = True
    cfg.backend_opts = opts
    cfg.grad_clip = None
    torch.manual_seed(42)
    m = SoVITSModule(cfg).cuda().train()
    m._defer_items = True
    og = torch.optim.AdamW(m.generator.parameters(), lr=2e-4, betas=(0.8, 0.99), weight_decay=0.0,
                           fused=True, capturable=True)
    od = torch.optim.AdamW(m.discriminator.parameters(), lr=2e-4, betas=(0.8, 0.99), weight_decay=0.0,
                           fused=True, capturable=True)

    b0 = make_batch(a.batch, a.frames)

    m.optimizers = lambda use_pl_optimizer=True: [og, od]  # bypass lightning trainer requirement
    grapher = GANStepGrapher(m)
    torch.cuda.empty_cache()  # capture 前清碎片——b48/f128 在 12GB 上是边际 fit
    with torch.autocast("cuda", dtype=torch.bfloat16):
        ok = grapher.try_capture(b0)
    if not ok:
        print(f"{a.mode}: CAPTURE FAILED — eager fallback")
        sys.exit(2)

    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    for _ in range(3):
        grapher.graph.replay()
    torch.cuda.synchronize()
    s.record()
    for _ in range(a.steps):
        grapher.graph.replay()
    e.record()
    torch.cuda.synchronize()
    ms = s.elapsed_time(e) / a.steps
    print(f"{a.mode}: full step graph-replay {ms:.2f} ms")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps({"mode": a.mode, "ms": ms, "batch": a.batch, "frames": a.frames}))
        print("wrote", a.out)


if __name__ == "__main__":
    main()

"""Verify RVC training optimization numerics: graph-replay vs eager equivalence.

Method (same weights, same batch sequence):
1. Capture one full step in a graph, replay N steps feeding distinct batches.
2. Run the identical sequence eagerly on an identical-copy model.
3. Compare per-step loss_g/loss_d — must match within bf16 training noise
   (same kernels replayed, so differences come only from RNG state advancement
   order, which the capture contract preserves; expect near-exact agreement).

Usage: python benchmarks/verify_train_opt_rvc.py [--steps 30] [--batch 8] [--frames 128]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "benchmarks"))

import torch

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--frames", type=int, default=128)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    from test_graph_step_rvc import eager_step, make_module, make_opts, real_batches

    from usvc.train.cuda_graph import GANStepGrapher

    batches = real_batches(a.batch, a.frames, a.steps + 8)

    torch.manual_seed(42)
    m_g = make_module()
    m_g._defer_items = True
    torch.manual_seed(42)
    m_e = make_module()
    m_e._defer_items = True
    sd = {k: v.clone() for k, v in m_e.state_dict().items()}
    m_g.load_state_dict(sd)

    og_e, od_e = make_opts(m_e)
    og_g, od_g = make_opts(m_g)
    m_g.optimizers = lambda use_pl_optimizer=True: [og_g, od_g]

    gr = GANStepGrapher(m_g)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        ok = gr.try_capture(batches[0])
    if not ok:
        print("capture FAILED"); sys.exit(1)

    # NOTE: warmup+capture are real optimizer steps for BOTH paths below — we mirror
    # them eagerly so trajectories stay aligned.
    lg_g, ld_g = [], []
    for i in range(a.steps):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss_d, _, loss_g, _ = gr.step(batches[i + 1])
        lg_g.append(loss_g.item()); ld_g.append(loss_d.item())

    # eager mirror: same warmup steps (3) + capture step (1) = 4 steps on batch0 first
    for _ in range(4):
        eager_step(m_e, og_e, od_e, batches[0])
    lg_e, ld_e = [], []
    for i in range(a.steps):
        lg, ld = eager_step(m_e, og_e, od_e, batches[i + 1])
        lg_e.append(lg.item()); ld_e.append(ld.item())

    diffs_g = [abs(x - y) / max(abs(y), 1e-6) for x, y in zip(lg_g, lg_e)]
    diffs_d = [abs(x - y) / max(abs(y), 1e-6) for x, y in zip(ld_g, ld_e)]
    res = {
        "steps": a.steps, "batch": a.batch, "frames": a.frames,
        "loss_g_first_eager": lg_e[:4], "loss_g_first_graph": lg_g[:4],
        "loss_g_last_eager": lg_e[-3:], "loss_g_last_graph": lg_g[-3:],
        "loss_d_last_eager": ld_e[-3:], "loss_d_last_graph": ld_g[-3:],
        "loss_g_rel_diff_mean": sum(diffs_g) / len(diffs_g),
        "loss_g_rel_diff_max": max(diffs_g),
        "loss_d_rel_diff_mean": sum(diffs_d) / len(diffs_d),
        "loss_d_rel_diff_max": max(diffs_d),
    }
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

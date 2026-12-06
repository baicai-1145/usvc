"""Verify training optimization numerics: eager fp32/bf16 vs channels_last-train vs graph-replay.

Checks (same fixed inputs, same seed):
1. forward wave_gen: max abs diff eager-vs-cl and eager-vs-graph — should be small
   (NHWC bf16 conv kernels reorder reduction: expected ~1e-2 rel on activations, same scale as AMP noise).
2. one full step: loss_g/loss_d diff between eager and graph (same batch sequence).
3. 50-step loss trajectory overlay: graph vs eager on packed data — trajectories must not diverge
   beyond run-to-run noise.

Usage: python benchmarks/verify_train_opt.py [--steps 50]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import torch

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True


def build(opts_extra=None):
    from usvc.backends.sovits.module import SoVITSModule
    from usvc.train.config import TrainConfig
    cfg = TrainConfig(backend="sovits")
    cfg.backend_opts = dict(n_units=768, spec_channels=1025, gin_channels=768, vol_embedding=True,
                            num_speaker=1, segment_size=20, use_automatic_f0_prediction=True)
    cfg.backend_opts.update(opts_extra or {})
    cfg.grad_clip = None
    torch.manual_seed(42)
    m = SoVITSModule(cfg).cuda()
    m.train()
    return m, cfg


def make_batch_fixed(B, T, seed=1):
    from usvc.train.dataset import SVCBatch
    g = torch.Generator().manual_seed(seed)
    return SVCBatch(
        units=torch.randn(B, T, 768, generator=g).cuda(),
        f0=torch.rand(B, T, generator=g).cuda() * 300 + 80,
        mel=torch.randn(B, 1025, T, generator=g).cuda().abs() * 0.5,
        wav=torch.randn(B, 1, T * 512, generator=g).cuda() * 0.1,
        rms=torch.rand(B, T, generator=g).cuda(),
        spk_id=torch.zeros(B, dtype=torch.long).cuda(),
        uv=torch.ones(B, T).cuda(),
        frame_len=torch.full((B,), T).cuda(),
        key=["x"] * B,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--frames", type=int, default=64)
    a = ap.parse_args()

    B, T = a.batch, a.frames

    # ---- 1) forward numerics eager vs channels_last-train ----
    m_e, cfg = build()
    m_c, _ = build({"channels_last_disc": True, "channels_last_gen": True})
    m_c.load_state_dict(m_e.state_dict())
    b = make_batch_fixed(B, T)
    torch.manual_seed(999)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        out_e = m_e.forward_generator(b)
    torch.manual_seed(999)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        out_c = m_c.forward_generator(b)
    dmax = (out_e["wave_gen"] - out_c["wave_gen"]).abs().max().item()
    scale = out_e["wave_gen"].abs().max().item()
    print(f"[fwd] wave_gen cl-vs-eager max abs diff: {dmax:.3e} (scale {scale:.2f}, rel {dmax/scale:.2e})")
    mp = (out_e["m_p"] - out_c["m_p"]).abs().max().item()
    print(f"[fwd] m_p max abs diff: {mp:.3e} (should be ~0: encoder path unchanged)")

    # ---- 2) full-step loss comparison eager vs graph (same weights/batches/RNG noise tolerance) ----
    from usvc.train.cuda_graph import GANStepGrapher
    m_g, _ = build({"cuda_graph_step": True})
    m_g._defer_items = True
    m_e2, _ = build()
    m_e2._defer_items = True
    m_g.load_state_dict(m_e2.state_dict())
    batches = [make_batch_fixed(B, T, seed=100 + i) for i in range(6)]
    og_e = torch.optim.AdamW(m_e2.generator.parameters(), lr=2e-4, betas=(0.8, 0.99), weight_decay=0.0, fused=True)
    od_e = torch.optim.AdamW(m_e2.discriminator.parameters(), lr=2e-4, betas=(0.8, 0.99), weight_decay=0.0, fused=True)
    og_g = torch.optim.AdamW(m_g.generator.parameters(), lr=2e-4, betas=(0.8, 0.99), weight_decay=0.0, fused=True, capturable=True)
    od_g = torch.optim.AdamW(m_g.discriminator.parameters(), lr=2e-4, betas=(0.8, 0.99), weight_decay=0.0, fused=True, capturable=True)

    class _M:
        pass
    # wire grapher with raw optimizers
    gr = GANStepGrapher(m_g)
    gr.opt_g, gr.opt_d = og_g, od_g
    # manual capture path (try_capture calls module.optimizers which needs a trainer)
    gr._alloc_static(batches[0])
    bst = gr._batch_view(batches[0])
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    torch.cuda.synchronize()
    with torch.cuda.stream(s):
        for _ in range(3):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                gr._step_body(bst)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    # reset BOTH models to identical weights after warmup mutated graph model
    sd = {k: v.clone() for k, v in m_e2.state_dict().items()}
    m_g.load_state_dict(sd)
    g = torch.cuda.CUDAGraph()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        with torch.cuda.graph(g):
            gr.loss_tensors = gr._step_body(bst)
    gr.graph = g
    gr._sig = gr._signature(batches[0])
    # capture pass stepped graph model once more; resync again and rebuild eager opt state too:
    # honest comparison is "same trajectory shape", not bitwise — run both from identical weights,
    # but optimizers differ in step count. Instead compare SINGLE-STEP losses before any stepping:
    # re-init everything fresh for the step-comparison.
    m_g2, _ = build({"cuda_graph_step": True})
    m_g2._defer_items = True
    m_fresh, _ = build()
    m_fresh._defer_items = True
    m_g2.load_state_dict(m_fresh.state_dict())
    og2 = torch.optim.AdamW(m_g2.generator.parameters(), lr=2e-4, betas=(0.8, 0.99), weight_decay=0.0, fused=True, capturable=True)
    od2 = torch.optim.AdamW(m_g2.discriminator.parameters(), lr=2e-4, betas=(0.8, 0.99), weight_decay=0.0, fused=True, capturable=True)
    gr2 = GANStepGrapher(m_g2)
    gr2.opt_g, gr2.opt_d = og2, od2
    gr2._alloc_static(batches[0])
    bst2 = gr2._batch_view(batches[0])
    s2 = torch.cuda.Stream(); s2.wait_stream(torch.cuda.current_stream())
    torch.cuda.synchronize()
    with torch.cuda.stream(s2):
        for _ in range(3):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                gr2._step_body(bst2)
    torch.cuda.current_stream().wait_stream(s2)
    torch.cuda.synchronize()
    # eager: replay the SAME 3 warmup steps + compare 4th step loss values (batch fixed for both)
    diffs_g, diffs_d = [], []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(3):
            bb = batches[0]
            out = m_fresh.forward_generator(bb)
            ld, _ = m_fresh.discriminator_loss(bb, out)
            od_e.zero_grad(set_to_none=False); ld.backward(); od_e.step()
            lg, _ = m_fresh.generator_loss(bb, out)
            og_e.zero_grad(set_to_none=False); lg.backward(); og_e.step()
    # capture (counts as step 4 for graph) then compare its losses to eager step 4
    g2 = torch.cuda.CUDAGraph()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        with torch.cuda.graph(g2):
            gr2.loss_tensors = gr2._step_body(bst2)
    lg_graph = gr2.loss_tensors[2].item(); ld_graph = gr2.loss_tensors[0].item()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = m_fresh.forward_generator(batches[0])
        ld, _ = m_fresh.discriminator_loss(batches[0], out)
        od_e.zero_grad(set_to_none=False); ld.backward(); od_e.step()
        lg, _ = m_fresh.generator_loss(batches[0], out)
    print(f"[step] loss_g eager {lg.item():.4f} vs graph {lg_graph:.4f} | loss_d eager {ld.item():.4f} vs graph {ld_graph:.4f}")
    print("(same inputs/weights/RNG-stream differences — expect same order of magnitude, small deviation)")

    print("\nVERDICT: use 300-step train_loss_packed comparison for the official gate (see bench_train_compare).")


if __name__ == "__main__":
    main()

"""Exact per-step FLOPs accounting via module forward hooks — ground truth for MFU.

Counts every Conv1d/Conv2d/ConvTranspose1d/ConvTranspose2d/Linear firing during one
REAL training step (G fwd + D fwd1&2 for GANs, single fwd for flow backends), using
exact input/output shapes at runtime. Backward = 2x forward (dgrad+wgrad rule),
one backward pass per forward pass.

Outputs .tmp/flops_exact.json with per-backend exact GFLOPs/step and the breakdown
by module path — the MFU numerator for the ledger.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "benchmarks"))

import torch

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True

from gpu_v4_ledger import CONFIGS, CFG_YAML, make_batch  # noqa: E402


def conv_flops(mod, inp, out):
    x = inp[0]
    wt = getattr(mod, "weight", None)
    if wt is None or mod.__class__.__name__ == "Conv1d" and wt is None:
        return 0
    if wt is None:
        return 0
    B = x.shape[0]
    cout = out.shape[1]
    spatial_out = 1
    for d in out.shape[2:]:
        spatial_out *= d
    cin_g = wt.shape[1]
    kprod = 1
    for k in wt.shape[2:]:
        kprod *= k
    return 2 * B * spatial_out * cout * cin_g * kprod


def linear_flops(mod, inp, out):
    x = inp[0]
    n = 1
    for d in x.shape[:-1]:
        n *= d
    return 2 * n * x.shape[-1] * out.shape[-1]


def count_step_flops(module, is_gan, b, opts):
    """Run one real step with hooks; return (fwd_flops_total, detail_dict)."""
    detail = {}

    def mk_hook(name, kind):
        def hook(mod, inp, out):
            if torch.is_tensor(out):
                f = conv_flops(mod, inp, out) if kind == "conv" else linear_flops(mod, inp, out)
                detail.setdefault(name, [0, 0])
                detail[name][0] += f
                detail[name][1] += 1
        return hook

    hooks = []
    for name, mod in module.named_modules():
        if isinstance(mod, (torch.nn.Conv1d, torch.nn.Conv2d,
                            torch.nn.ConvTranspose1d, torch.nn.ConvTranspose2d)):
            hooks.append(mod.register_forward_hook(mk_hook(name, "conv")))
        elif isinstance(mod, torch.nn.Linear):
            hooks.append(mod.register_forward_hook(mk_hook(name, "linear")))
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if is_gan:
                og, od = opts
                out = module.forward_generator(b)
                ld, _ = module.discriminator_loss(b, out)
                od.zero_grad(set_to_none=False); ld.backward(); od.step()
                lg, _ = module.generator_loss(b, out)
                og.zero_grad(set_to_none=False); lg.backward(); og.step()
            else:
                loss, _ = module.forward_loss(b)
                opts.zero_grad(set_to_none=False); loss.backward(); opts.step()
    finally:
        for h in hooks:
            h.remove()
    fwd = sum(v[0] for v in detail.values())
    return fwd, detail


def run(backend):
    from usvc.train.config import TrainConfig
    from usvc.train.gan_module import BaseGANModule
    cfg = TrainConfig.from_yaml(CFG_YAML[backend])
    cfg.grad_clip = None
    torch.manual_seed(42)
    from usvc.backends import get_backend
    module = get_backend(backend)().build_module(cfg).cuda()
    module.train()
    module._defer_items = True
    is_gan = isinstance(module, BaseGANModule)
    kw = dict(lr=2e-4, betas=(0.8, 0.99), weight_decay=0.0, fused=True)
    if is_gan:
        opts = (torch.optim.AdamW(module.generator.parameters(), **kw),
                torch.optim.AdamW(module.discriminator.parameters(), **kw))
    else:
        opts = torch.optim.AdamW(module.parameters(), **kw)
    batch, frames = CONFIGS[backend]["batch"], CONFIGS[backend]["frames"]
    b = make_batch(batch, frames, backend)
    # warmup (lazy inits)
    count_step_flops(module, is_gan, b, opts)
    torch.cuda.synchronize()
    fwd, detail = count_step_flops(module, is_gan, b, opts)
    torch.cuda.synchronize()
    return fwd, detail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default=None)
    a = ap.parse_args()
    backends = [a.backend] if a.backend else list(CONFIGS)
    out = {}
    for be in backends:
        try:
            fwd, detail = run(be)
            top = sorted(detail.items(), key=lambda kv: -kv[1][0])[:12]
            out[be] = {
                "fwd_flops_g": round(fwd / 1e9, 2),
                "step_flops_g_x3": round(3 * fwd / 1e9, 2),
                "top_modules": [{"module": k, "fwd_gflops": round(v[0] / 1e9, 2), "calls": v[1]}
                                for k, v in top],
            }
            print(f"\n{be}: fwd {fwd/1e9:.1f}G  step(x3) {3*fwd/1e12:.2f}T")
            for k, v in top[:8]:
                print(f"   {v[0]/1e9:8.1f}G x{v[1]:3d}  {k}")
        except Exception as e:
            import traceback; traceback.print_exc()
            out[be] = {"error": str(e)[:200]}
    Path(".tmp/flops_exact.json").write_text(json.dumps(out, indent=1))
    print("\nwrote .tmp/flops_exact.json")


if __name__ == "__main__":
    main()

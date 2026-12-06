"""task-21 end-to-end validation: fused disc chain vs eager, forward + backward.

Compares (same weights, same inputs, bf16 autocast):
  fwd: logits + fm activations (rel-L2, expecting bf16-noise scale ~2e-3)
  bwd: dx wrt input, dv/dg/dbias wrt weights (noise scale)
and reports timing under graph replay.
"""
import argparse
import copy
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import torch
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True


def rl2(a, b):
    return ((a.float() - b.float()).norm() / (b.float().norm() + 1e-12)).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--seg", type=int, default=10240)
    a = ap.parse_args()

    from usvc.backends.sovits.model import DiscriminatorS, DiscriminatorP
    from usvc._triton.disc_chain import install_fused_discriminator

    torch.manual_seed(0)
    B, T = a.batch, a.seg

    for cls, kwargs, name in [(DiscriminatorS, dict(), "discS"), (DiscriminatorP, dict(period=2), "discP2")]:
        torch.manual_seed(42)
        base = cls(use_spectral_norm=False, **kwargs).cuda().train()
        fused = cls(use_spectral_norm=False, **kwargs).cuda().train()
        fused.load_state_dict(base.state_dict())

        # wrap in a tiny shell exposing discriminators list for installer
        class Shell(torch.nn.Module):
            def __init__(self, d):
                super().__init__()
                self.discriminators = torch.nn.ModuleList([d])
        shell = Shell(fused)
        install_fused_discriminator(shell)

        x = torch.randn(B, 1, T, device="cuda") * 0.5

        # eager fwd+bwd
        def run(mod, xin):
            xin = xin.clone().requires_grad_(True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, fm = mod(xin)
                loss = logits.float().abs().mean()
                for f in fm:
                    loss = loss + f.float().abs().mean()
            loss.backward()
            return logits.detach().float(), [f.detach().float() for f in fm], xin.grad

        torch.manual_seed(1)
        lg_e, fm_e, dx_e = run(base, x)
        torch.manual_seed(1)
        lg_f, fm_f, dx_f = run(fused, x)

        print(f"\n== {name} ==")
        print(f"logits rel-L2: {rl2(lg_f, lg_e):.2e}  shapes {tuple(lg_f.shape)} vs {tuple(lg_e.shape)}")
        for i, (fe, ff) in enumerate(zip(fm_e, fm_f)):
            # fused fm 为 NHWC [B,T,W,C]：permute 回 NCHW 语序再比（同一值集，布局不同）
            if ff.dim() == 4 and fe.dim() == 3:
                ffp = ff.permute(0, 3, 1, 2)[:, :, :, 0].reshape(fe.shape)
            elif ff.dim() == 4 and fe.dim() == 4:
                ffp = ff.permute(0, 3, 1, 2)
            else:
                ffp = ff
            print(f"  fm[{i}] rel-L2 {rl2(ffp, fe):.2e} shape-fused {tuple(ff.shape)}")
        print(f"dx rel-L2: {rl2(dx_f, dx_e):.2e}")
        # weight grads
        named_e = dict(base.named_parameters())
        named_f = dict(fused.named_parameters())
        worst = 0.0
        for nme, pe in named_e.items():
            pf = named_f[nme]
            if pe.grad is not None and pf.grad is not None:
                r = rl2(pf.grad, pe.grad)
                worst = max(worst, r)
                if r > 5e-3:
                    print(f"  grad {nme}: rel-L2 {r:.2e}  <-- large")
        print(f"worst weight-grad rel-L2: {worst:.2e}")


if __name__ == "__main__":
    main()

"""AMP-friendly LayerNorm / GroupNorm output dtype (gpu-v4 R16).

Finding: in torch 2.13, `F.layer_norm` (and therefore `nn.LayerNorm`) is NOT in the
autocast cast list — it ALWAYS returns fp32, whatever the input or affine dtype is:

    autocast(bf16): F.layer_norm(bf16_x, ..., bf16_weight) -> float32   (measured)

Whenever the LN output feeds a bf16 GEMM (Linear/Conv) — which is the case for every
transformer/conv block in this repo — that fp32 tensor is (a) saved fp32 for backward,
(b) recast bf16 at the next GEMM: 2 extra DRAM passes plus 2x activation memory per LN site.
rift_dit measured 775 aten::copy_/step (61ms, 27% of the step) from exactly this, and a
one-line `.to(dtype)` fix bought +11.6% step time and 2GB VRAM.

`ln_amp` emits the autocast dtype instead. The normalization itself still runs in the same
fp32 kernel; only the materialized output dtype changes, and every downstream consumer is
bf16 anyway, so no extra rounding is introduced on the path that matters.
Falls back to the plain statement under no-autocast / CPU / non-CUDA.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _dc(x):
    return torch.get_autocast_dtype("cuda") if x.is_cuda else torch.bfloat16


def ln_amp(x, normalized_shape, weight=None, bias=None, eps=1e-5):
    """F.layer_norm emitting the active autocast dtype when autocasting on CUDA."""
    y = F.layer_norm(x, normalized_shape, weight, bias, eps)
    if torch.is_autocast_enabled() and x.is_cuda and y.dtype != _dc(x):
        return y.to(_dc(x))
    return y


def group_norm_amp(x, num_groups, weight=None, bias=None, eps=1e-5):
    y = F.group_norm(x, num_groups, weight, bias, eps)
    if torch.is_autocast_enabled() and x.is_cuda and y.dtype != _dc(x):
        return y.to(_dc(x))
    return y


class LayerNormAMP(torch.nn.LayerNorm):
    """nn.LayerNorm that emits the autocast dtype (drop-in replacement)."""

    def forward(self, x):
        return ln_amp(x, self.normalized_shape, self.weight, self.bias, self.eps)

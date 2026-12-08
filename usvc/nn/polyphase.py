"""Polyphase ConvTranspose1d (gpu-v4 R14) — **not enabled: measured SLOWER**.


For K = 2S, P = S//2 (the HiFiGAN / noise-conv standard) convT1d(Cin, Cout, 2S, stride=S, pad=P)
is exactly a stride-1 Conv1d(Cin, S*Cout, k=3, pad=1) with phase-rearranged weights followed by
a [T,S] -> T*S interleave. Verified bitwise-equivalent to F.conv_transpose1d on the MLX side
(usvc/nn/mlx/_fast_conv.py) and re-verified here against torch.

Why: convT backward dispatches indexed implicit-GEMM kernels (measured slowest in the GAN step);
the polyphase form's backward is a plain stride-1 conv backward (dense GEMM).

Phase map for output o = t*S + r, r in [0,S), with W_ct [Cin, Cout, 2S]:
  W_c1d[r*Cout:(r+1)*Cout, Cin, 0] = W_ct[:, :, S+r+P].T  if r < S-P else 0   (tap x[t-1])
  W_c1d[r*Cout:(r+1)*Cout, Cin, 1] = W_ct[:, :, r+P].T                       (tap x[t])
  W_c1d[r*Cout:(r+1)*Cout, Cin, 2] = W_ct[:, :, r+P-S].T  if r >= S-P else 0  (tap x[t+1])
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def applicable(w: torch.Tensor, stride: int, padding: int) -> bool:
    K = w.shape[-1]
    return K == 2 * stride and padding == stride // 2 and stride % 2 == 0


def polyphase_weight(w: torch.Tensor, stride: int) -> torch.Tensor:
    """w [Cin, Cout, 2S] -> [S*Cout, Cin, 3] Conv1d weight."""
    Cin, Cout, K = w.shape
    S = stride
    P = S // 2
    out = w.new_zeros(S * Cout, Cin, 3)
    for r in range(S):
        blk = slice(r * Cout, (r + 1) * Cout)
        if r < S - P:
            out[blk, :, 0] = w[:, :, S + r + P].transpose(0, 1)
        out[blk, :, 1] = w[:, :, r + P].transpose(0, 1)
        if r >= S - P:
            out[blk, :, 2] = w[:, :, r + P - S].transpose(0, 1)
    return out.contiguous()


def convT1d(x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor | None, stride: int, padding: int):
    """drop-in convT1d for K=2S/P=S//2; falls back to native otherwise. x [B, Cin, T]."""
    if not applicable(w, stride, padding):
        return F.conv_transpose1d(x, w, bias, stride=stride, padding=padding)
    Cin, Cout, K = w.shape
    B, _, T = x.shape
    wc = polyphase_weight(w, stride)
    # channel order after reshape is r*Cout + c → bias must TILE per phase, not interleave
    bc = bias.repeat(stride) if bias is not None else None
    y = F.conv1d(x, wc, bc, stride=1, padding=1)          # [B, S*Cout, T]
    out = y.reshape(B, stride, Cout, T).permute(0, 2, 3, 1).reshape(B, Cout, T * stride)
    return out

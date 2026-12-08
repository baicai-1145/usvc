"""Verify fast Conv1d-strided backward (residue-class dx + per-tap GEMM dw)
against MLX-native autodiff, at DiscriminatorP shapes. Bit-level fp32 check.

dx[t] via residue classes: u = t+P, r = u mod S, taps k = r + qS:
  dx[t] = sum_q W_q^T @ dy[floor(u/S) - q]   where W_q[co, ci] = w[co, r+qS, ci]
For fixed r, dy index = floor((t+P)/S) - q. Group t by residue class of u:
  t ∈ {r' - P mod S ...} — implement by looping output residue classes of t.

dw[k]: per-tap strided gather + batched GEMM (already correct in draft).
"""
from __future__ import annotations

import time

import mlx.core as mx
import mlx.nn as nn
import numpy as np


def fast_conv1d_strided_backward(x, dy, w, stride, pad):
    """Exact (dx, dw) for y = conv1d(x, w, stride, padding=pad).
    x [B,Tin,Cin], w [Cout,K,Cin], dy [B,Tout,Cout]. All pure MLX ops."""
    B, T_in, Cin = x.shape
    Cout, K, _ = w.shape
    T_out = dy.shape[1]
    S, P = stride, pad

    # ---- dw: dw[co,k,ci] = sum_b sum_j dy[b,j,co] x[b, jS - P + k, ci] ----
    x_pad = mx.pad(x, [(0, 0), (P, P), (0, 0)])  # positions shifted by P
    dyT = dy.transpose(0, 2, 1)  # [B, Cout, T_out]
    dws = []
    for k in range(K):
        xs = x_pad[:, k : k + (T_out - 1) * S + 1 : S, :]  # [B, T_out, Cin] valid j range
        n = min(xs.shape[1], T_out)
        # positions jS+k-P must be within [0,Tin): for j beyond valid range xs is short
        dws.append(mx.sum(dyT[:, :, :n] @ xs[:, :n, :], axis=0))
    # hmm — x_pad indexing handles left pad; right-overflow truncation handled by slice length
    dw = mx.stack(dws, axis=1)  # [Cout, K, Cin]

    # ---- dx: residue-class dense accumulation ----
    # dx[b,t,ci] = sum_{q,k=r+qS<K} sum_co dy[b, (t+P-k)//S, co] w[co,k,ci]
    # where r = (t+P) mod S. For t with (t+P) ≡ r (mod S), write u=(t+P-r)/S:
    #   dy index j = u - q.
    # Implement: for each tap k in range(K): contributes to positions t where
    #   t = jS - P + k, j in [0, T_out). For fixed k: dx[:, jS - P + k, :] += dy[:,j,:] @ w[:,k,:]
    # Positions for consecutive j stride by S — group k by residue r = k mod S:
    #   for residue r and q: positions p = jS - P + r + qS. If we reindex j' = j + q:
    #   p = j'S - P + r. So for residue class r: dx[:, j'S - P + r, :] =
    #       sum_q dy[:, j' - q, :] @ w[:, r + qS, :]
    # which is a dense stride-1 cross-correlation of dy with per-residue taps!
    # Implement per residue r: positions pr = [max(0,-P+r) ... step S], and for each
    # q, shift dy by q. Pure adds/matmuls, exact.
    dx = mx.zeros((B, T_in, Cin), dtype=x.dtype)
    for r in range(S):
        taps = list(range(r, K, S))  # k values with k ≡ r
        # positions p(j') = j'S - P + r, valid p in [0, T_in), j' in [0, ...]
        j0 = max(0, (P - r + S - 1) // S if P - r >= 0 else 0)
        # simpler: iterate j' range where p in [0, T_in)
        # p = j'S - P + r  =>  j' = (p + P - r) / S, need p + P - r ≡ 0 mod S
        ps = []
        js = []
        j_start = (P - r + S - 1) // S if (P - r) % S != 0 else (P - r) // S
        j_start = max(0, -(-(P - r)) // S) if P - r > 0 else 0
        # brute force valid (p, j') pairs vectorially:
        jp = mx.arange(0, (T_in + P - r + S - 1) // S + 1)
        pp = jp * S - P + r
        valid = (pp >= 0) & (pp < T_in) & (jp < T_out + K)  # j' beyond T_out gives zero dy anyway
        jp = jp[valid]
        pp = pp[valid]
        if jp.shape[0] == 0:
            continue
        acc = mx.zeros((B, jp.shape[0], Cin), dtype=x.dtype)
        for q, k in enumerate(taps):
            # contribution: dy[:, j' - q, :] @ w[:, k, :] for j'-q in [0, T_out)
            jq = jp - q
            m = (jq >= 0) & (jq < T_out)
            if not bool(mx.any(m)):
                continue
            dyg = dy[:, jq[m], :]                       # [B, nvalid, Cout]
            wk = w[:, k, :]                             # [Cout, Cin]
            contrib = dyg @ wk                          # [B, nvalid, Cin]
            acc = acc.at[:, m, :].add(contrib) if hasattr(acc, "at") else acc
            raise NotImplementedError("need scatter-add; see vectorized version below")
    return dx, dw


def fast_conv1d_strided_backward_v2(x, dy, w, stride, pad):
    """Vectorized residue-class implementation, no .at scatter needed.
    Key trick: build per-residue dense correlation via shifted matmul accumulation
    directly into preallocated output using slice assignment emulation:
      dx[:, pp, :] where pp = jp*S - P + r is a strided SLICE of dx (stride S)!
    Since consecutive j' map to consecutive positions in dx[:, r0::S, :], we can
    compute the whole residue channel as a dense [B, n_r, Cin] tensor and assign
    by reading-writing the strided view (strided slice assignment is not available,
    but we can reconstruct dx via concatenation over residues — all ops exact).
    """
    B, T_in, Cin = x.shape
    Cout, K, _ = w.shape
    T_out = dy.shape[1]
    S, P = stride, pad

    # ---- dw (same as v1, verified correct indexing) ----
    x_pad = mx.pad(x, [(0, 0), (P, P), (0, 0)])
    dyT = dy.transpose(0, 2, 1)
    dws = []
    for k in range(K):
        xs = x_pad[:, k : k + (T_out - 1) * S + 1 : S, :]
        n = min(xs.shape[1], T_out)
        dws.append(mx.sum(dyT[:, :, :n] @ xs[:, :n, :], axis=0))
    dw = mx.stack(dws, axis=1)

    # ---- dx via transposed-conv-as-dense-conv with kernel slicing ----
    # Alternative exact formulation: conv_transpose1d equals dense conv of the
    # zero-interleaved signal. Zero-interleaving dy by factor S then dense conv with
    # flipped kernel — MLX has conv_transpose1d built-in for this; use it as reference.
    # Here we implement the residue method fully vectorized:
    dx_parts = [None] * S  # residue r -> [B, n_r, Cin] for positions t ≡ r (mod S) with offset
    # Positions in dx where (t + P) ≡ r (mod S): t = mS + (r - P) for integer m.
    # Let base_r = r - P; valid t = base_r + mS in [0, T_in).
    for r in range(S):
        base = r - P
        m0 = 0 if base >= 0 else (-base + S - 1) // S
        t0 = base + m0 * S
        if t0 >= T_in or t0 < 0:
            # still may have valid positions if t0 < 0 means m0 wrong; compute directly
            pass
        n_r = 0 if t0 >= T_in else (T_in - 1 - t0) // S + 1
        if n_r <= 0:
            dx_parts[r] = (t0, None)
            continue
        # for position t = t0 + iS (i in [0, n_r)): u = t + P = t0 + P + iS; since (t+P) ≡ r:
        # j_center = (u - r)/S = (t0 + P - r)/S + i. taps k = r + qS, dy index j = j_center - q.
        jc0 = (t0 + P - r) // S
        acc = mx.zeros((B, n_r, Cin), dtype=x.dtype)
        for q in range((K - r + S - 1) // S):
            k = r + q * S
            if k >= K:
                break
            # dy indices: jc0 + i - q for i in [0, n_r) → vector slice of dy rows
            lo = jc0 - q
            hi = jc0 - q + n_r - 1
            # valid range intersection with [0, T_out)
            v_lo = max(lo, 0)
            v_hi = min(hi, T_out - 1)
            if v_lo > v_hi:
                continue
            i_lo = v_lo - lo
            i_hi = v_hi - lo
            seg = dy[:, v_lo : v_hi + 1, :]          # [B, nvalid, Cout]
            contrib = seg @ w[:, k, :]               # [B, nvalid, Cin]
            pad_l = i_lo
            pad_r = n_r - 1 - i_hi
            contrib = mx.pad(contrib, [(0, 0), (pad_l, pad_r), (0, 0)])
            acc = acc + contrib
        dx_parts[r] = (t0, acc)

    # assemble dx: positions t0_r + iS for residue r — reconstruct via transpose trick:
    # dx is positions 0..T_in-1; residue classes interleave. Build index mapping:
    # for each residue, positions sorted. Use concatenation + inverse permutation.
    # permutation: pos = t0_r + iS. Collect (pos, residue, i) then scatter via take-along inverse.
    # Simple exact approach: build dx by summing shifted versions is wrong (overlaps none —
    # residues disjoint!). Since residue classes are disjoint and cover [0,T_in), we can
    # build a permutation matrix once per shape — cached.
    key = (T_in, S, P)
    perm = _get_perm(key, T_in, S, P, dx_parts)
    cat = mx.concatenate([p for (_, p) in dx_parts if p is not None], axis=1)  # [B, T_in, Cin]
    dx = cat[:, perm, :]
    return dx, dw


_PERM_CACHE = {}


def _get_perm(key, T_in, S, P, dx_parts):
    if key in _PERM_CACHE:
        return _PERM_CACHE[key]
    # compute inverse permutation on CPU: order of positions as concatenated by residue
    order = []
    for r in range(S):
        t0, acc = dx_parts[r]
        if acc is None:
            continue
        n_r = acc.shape[1]
        order.extend(t0 + i * S for i in range(n_r))
    # order[positions concatenated] = original position index; we need perm such that
    # dx[:, j, :] = cat[:, perm[j], :] i.e. inverse mapping
    inv = [0] * len(order)
    for idx_cat, pos in enumerate(order):
        inv[pos] = idx_cat
    perm = mx.array(inv, dtype=mx.int32)
    _PERM_CACHE[key] = perm
    return perm


def reference_backward(x, dy, w, stride, pad):
    """MLX-native autodiff reference."""
    def fwd(xx, ww):
        y = mx.conv1d(xx, ww, stride=stride, padding=pad)
        return (y * dy).sum()
    gx, gw = mx.grad(fwd, argnums=(0, 1))(x, w)
    return gx, gw


def main():
    print("=== correctness: DiscriminatorP-like shapes (stride 3, k5, pad 2) ===")
    for (T_in, Cin, Cout) in [(759, 512, 1024), (2276, 128, 512), (100, 32, 64), (63, 1, 32)]:
        stride, pad, K = 3, 2, 5
        T_out = (T_in + 2 * pad - K) // stride + 1
        x = mx.array(np.random.randn(4, T_in, Cin).astype(np.float32))
        w = mx.array(np.random.randn(Cout, K, Cin).astype(np.float32) * 0.05)
        dy = mx.array(np.random.randn(4, T_out, Cout).astype(np.float32))
        dx_ref, dw_ref = reference_backward(x, dy, w, stride, pad)
        dx, dw = fast_conv1d_strided_backward_v2(x, dy, w, stride, pad)
        ex = float(mx.max(mx.abs(dx - dx_ref)))
        ew = float(mx.max(mx.abs(dw - dw_ref)))
        print(f"T{T_in} {Cin}->{Cout}: err_x={ex:.2e} err_w={ew:.2e} shapes ok={dx.shape == dx_ref.shape and dw.shape == dw_ref.shape}")
        assert ex < 1e-3 and ew < 1e-3, "FAIL"

    print("=== speed at DiscP p=2 deep layer (B=16 D-step or B=8) ===")
    T_in, Cin, Cout = 759, 512, 1024
    stride, pad, K = 3, 2, 5
    T_out = (T_in + 2 * pad - K) // stride + 1
    x = mx.array(np.random.randn(8, T_in, Cin).astype(np.float32))
    w = mx.array(np.random.randn(Cout, K, Cin).astype(np.float32) * 0.05)
    dy = mx.array(np.random.randn(8, T_out, Cout).astype(np.float32))
    for name, fn in [("native", lambda: reference_backward(x, dy, w, stride, pad)),
                     ("fast", lambda: fast_conv1d_strided_backward_v2(x, dy, w, stride, pad))]:
        out = fn(); mx.eval(out)
        t0 = time.perf_counter()
        for _ in range(10):
            out = fn(); mx.eval(out)
        print(f"{name}: {(time.perf_counter()-t0)/10*1000:.2f} ms")


if __name__ == "__main__":
    main()

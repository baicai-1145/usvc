"""Triton NHWC-native fused conv kernels for the shared sovits/RVC GAN discriminator (task-21)。

动机（benchmarks/bench_disc_chain.py + bench_disc_shapes.py 实测，b48/f128 训练配置）：
判别器全链 isolated ~110ms+，cudnn 对 grouped conv1d 落 dgrad2d_grouped_direct（无 tensor
core，dgrad 占 backward 大头）；全步 59ms 纯 nchw<->nhwc 转置。cudnn tensor-core conv 内核
全部 NHWC-native——本模块以 NHWC 实现判别器卷积链原语（conv+bias+leaky 融合、pre-activation
存储 + prologue leaky 重构），一次消除 conv 低效+转置+glue。

数学契约：
- fp32 累加 implicit GEMM（ci-fastest），与 cudnn 累加顺序不同：bf16 下不保证逐位，
  属同级舍入重排（同 task-20 fused_conv1d 契约）。fp32 输入时 tl.dot 默认 tf32
  （训练路径不触发——autocast 下张量全 bf16）。
- leaky/bias 逐元素单舍入，融合逐位；pre-activation 存 bf16 与 autocast eager 一致。
- 布局：x/y 为 [B, T, W, C] NHWC contiguous（纯 conv1d 时 W=1）；权重 torch 原生
  [Co, Cpg_in, K]。
- disc-P conv2d(kh=5,kw=1,s=(3,1),pad=(2,0))：W 维 identity → H 展平等价 conv1d(k5,s3,pad2)，
  W 作为内层 ride-along 维。

group 对齐：GEMM tile 不跨 group（cpg<16 时 lane mask 补齐，浪费可接受——l4/小层走 cudnn fallback）。
strided dgrad 的 GEMM 化：按输入时间 residue class r = tin mod S 分解——同一 class 内
t0 = n + shift(kk) 为常数偏移，权重 tile 仅依赖 reduction 维，tensor-core GEMM 成立。
"""
import torch

from ._compat import _HAS_TRITON

if _HAS_TRITON:
    import triton
    import triton.language as tl
else:
    class _TritonStub:
        @staticmethod
        def jit(fn=None, **kw):
            return fn if fn is not None else (lambda f: f)
    triton = _TritonStub()
    tl = None

LRELU_SLOPE = 0.1


if _HAS_TRITON:

    @triton.jit
    def _gconv_fwd_kernel(
        x_ptr, w_ptr, pre_ptr, act_ptr, bias_ptr,
        B, T_in, T_out, W, Cin, Cout,
        CPG_IN: tl.constexpr, CPG_OUT: tl.constexpr,
        K: tl.constexpr, PAD: tl.constexpr, STRIDE: tl.constexpr,
        TILES_PER_GRP: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_CO: tl.constexpr, BLOCK_K: tl.constexpr,
        HAS_BIAS: tl.constexpr, FUSE_LEAKY_IN: tl.constexpr,
        FUSE_LEAKY_OUT: tl.constexpr,
        SLOPE: tl.constexpr,
    ):
        """pre[b,t,w,co] = sum xin[b, t*S+kk-PAD, w, g*CPG_IN+ci]·w[co,ci,kk] + bias
        grid (m-tiles, G·TILES_PER_GRP)。co-tile 恒在单 group 内（lane 可 pad）。"""
        pid_m = tl.program_id(0)
        pid_co = tl.program_id(1)
        g = pid_co // TILES_PER_GRP
        ct = pid_co % TILES_PER_GRP
        co = g * CPG_OUT + ct * BLOCK_CO + tl.arange(0, BLOCK_CO)
        co_mask = co < (g + 1) * CPG_OUT  # group 内 lane 有效

        m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        TW = T_out * W
        m_mask = m < B * TW
        b = m // TW
        rem = m % TW
        t0 = rem // W
        w = rem % W

        CK = CPG_IN * K
        acc = tl.zeros([BLOCK_M, BLOCK_CO], dtype=tl.float32)
        for k0 in range(0, CK, BLOCK_K):
            ck = k0 + tl.arange(0, BLOCK_K)
            ck_mask = ck < CK
            ci = ck % CPG_IN  # ci-fastest
            kk = ck // CPG_IN
            ti = t0[:, None] * STRIDE + kk[None, :] - PAD
            xm = m_mask[:, None] & ck_mask[None, :] & (ti >= 0) & (ti < T_in)
            xa = (b[:, None] * T_in * W * Cin + ti * W * Cin + w[:, None] * Cin
                  + g * CPG_IN + ci[None, :])
            xv = tl.load(x_ptr + xa, mask=xm, other=0.0)
            if FUSE_LEAKY_IN:
                xf = xv.to(tl.float32)
                xv = tl.where(xf > 0.0, xf, xf * SLOPE).to(xv.dtype)
            widx = ci * K + kk  # 权重原生 [co,ci,kk]（kk-fastest within ci）
            wv = tl.load(w_ptr + co[None, :] * CK + widx[:, None],
                         mask=co_mask[None, :] & ck_mask[:, None], other=0.0)
            acc = tl.dot(xv, wv, acc, out_dtype=tl.float32)
        if HAS_BIAS:
            bv = tl.load(bias_ptr + co, mask=co_mask, other=0.0)
            acc = acc + bv.to(tl.float32)[None, :]
        ya = b[:, None] * TW * Cout + t0[:, None] * W * Cout + w[:, None] * Cout + co[None, :]
        om = m_mask[:, None] & co_mask[None, :]
        tl.store(pre_ptr + ya, acc.to(pre_ptr.dtype.element_ty), mask=om)
        if FUSE_LEAKY_OUT:
            av = tl.where(acc > 0.0, acc, acc * SLOPE)
            tl.store(act_ptr + ya, av.to(act_ptr.dtype.element_ty), mask=om)

    @triton.jit
    def _gconv_dgrad_kernel(
        dy_ptr, w_ptr, dx_ptr, pre_ptr,
        B, T_in, T_out, W, Cin, Cout,
        CPG_IN: tl.constexpr, CPG_OUT: tl.constexpr,
        K: tl.constexpr, PAD: tl.constexpr, STRIDE: tl.constexpr,
        TILES_PER_GRP: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_CI: tl.constexpr, BLOCK_K: tl.constexpr,
        FUSE_LEAKY_IN: tl.constexpr,
        SLOPE: tl.constexpr,
    ):
        """dx[b,tin,w,ci] = [leaky'(pre)]·Σ dy[b,t0,w,co]·w[co,ci,kk]，strided transpose conv。
        residue-class 分解：grid 轴2 = r ∈ [0,S)，tin = r + n·S；
        kk = (r+PAD) mod S + rr·S，t0 = n + ((r+PAD-kk)/S) 精确整数。
        ci-tile 恒在单 group 内。grid (m-tiles, G·TILES_PER_GRP, S)。"""
        pid_m = tl.program_id(0)
        pid_ci = tl.program_id(1)
        r = tl.program_id(2)
        g = pid_ci // TILES_PER_GRP
        ct = pid_ci % TILES_PER_GRP
        ci = g * CPG_IN + ct * BLOCK_CI + tl.arange(0, BLOCK_CI)
        ci_mask = ci < (g + 1) * CPG_IN

        nlen = (T_in - r + STRIDE - 1) // STRIDE
        m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        NW = nlen * W
        m_mask = m < B * NW
        b = m // NW
        rem = m % NW
        n = rem // W
        w = rem % W
        tin = r + n * STRIDE

        q0 = r + PAD
        base_kk = q0 % STRIDE
        RMAX: tl.constexpr = (K + STRIDE - 1) // STRIDE
        CK = RMAX * CPG_OUT
        acc = tl.zeros([BLOCK_M, BLOCK_CI], dtype=tl.float32)
        for k0 in range(0, CK, BLOCK_K):
            ck = k0 + tl.arange(0, BLOCK_K)
            ck_mask = ck < CK
            rr = ck // CPG_OUT
            j = ck % CPG_OUT
            kk = base_kk + rr * STRIDE  # [BK] kernel tap
            shift = (q0 - kk) // STRIDE  # 精确整数（kk ≡ q0 mod S）；kk>K 时无效被 mask
            t0 = n[:, None] + shift[None, :]
            valid = (kk[None, :] < K) & (t0 >= 0) & (t0 < T_out) & ck_mask[None, :] & m_mask[:, None]
            co = g * CPG_OUT + j
            dya = (b[:, None] * T_out * W * Cout + t0 * W * Cout + w[:, None] * Cout + co[None, :])
            dyv = tl.load(dy_ptr + dya, mask=valid, other=0.0)
            wa = (g * CPG_OUT + j)[:, None] * (CPG_IN * K) + (ci[None, :] - g * CPG_IN) * K + kk[:, None]
            wv = tl.load(w_ptr + wa,
                         mask=(ck_mask[:, None] & (kk[:, None] < K)) & ci_mask[None, :], other=0.0)
            acc = tl.dot(dyv, wv, acc, out_dtype=tl.float32)
        if FUSE_LEAKY_IN:
            pa = b[:, None] * T_in * W * Cin + tin[:, None] * W * Cin + w[:, None] * Cin + ci[None, :]
            pv = tl.load(pre_ptr + pa, mask=m_mask[:, None] & ci_mask[None, :], other=0.0)
            scale = tl.where(pv.to(tl.float32) > 0.0, 1.0, SLOPE)
            acc = acc * scale
        xa = b[:, None] * T_in * W * Cin + tin[:, None] * W * Cin + w[:, None] * Cin + ci[None, :]
        tl.store(dx_ptr + xa, acc.to(dx_ptr.dtype.element_ty),
                 mask=m_mask[:, None] & ci_mask[None, :])

    @triton.jit
    def _gconv_wgrad_kernel(
        dy_ptr, x_ptr, dw_ptr,
        B, T_in, T_out, W, Cin, Cout,
        CPG_IN: tl.constexpr, CPG_OUT: tl.constexpr,
        K: tl.constexpr, PAD: tl.constexpr, STRIDE: tl.constexpr,
        TILES_PER_GRP: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_CO: tl.constexpr, BLOCK_CI: tl.constexpr,
        FUSE_LEAKY_IN: tl.constexpr,
        SLOPE: tl.constexpr,
        MSPLIT: tl.constexpr,
    ):
        """dw[co,ci,kk] += Σ_{b,t0,w} dy[b,t0,w,co]·xin[b, t0·S+kk-PAD, w, g·CPG_IN+ci]
        grid 轴0 = (g, kk, co-tile) 展平；轴1 = M-split（fp32 atomic 归并）。
        ci 维一次覆盖整个 CPG_IN（pad 到 16）。"""
        pid = tl.program_id(0)
        sp = tl.program_id(1)
        n_ci_tiles = tl.cdiv(CPG_IN, BLOCK_CI)
        kk = pid % K
        rest = pid // K
        ct = rest % TILES_PER_GRP
        rest2 = rest // TILES_PER_GRP
        it = rest2 % n_ci_tiles
        g = rest2 // n_ci_tiles
        co = g * CPG_OUT + ct * BLOCK_CO + tl.arange(0, BLOCK_CO)
        ci = g * CPG_IN + it * BLOCK_CI + tl.arange(0, BLOCK_CI)
        co_mask = co < (g + 1) * CPG_OUT
        ci_mask = ci < (g + 1) * CPG_IN

        M = B * T_out * W
        len_per = tl.cdiv(M, MSPLIT)
        m_lo = sp * len_per
        m_hi = tl.minimum(m_lo + len_per, M)

        acc = tl.zeros([BLOCK_CO, BLOCK_CI], dtype=tl.float32)
        TW = T_out * W
        for m0 in range(m_lo, m_hi, BLOCK_M):
            m = m0 + tl.arange(0, BLOCK_M)
            mm = m < m_hi
            b = m // TW
            rem = m % TW
            t0 = rem // W
            w = rem % W
            dya = b[:, None] * TW * Cout + t0[:, None] * W * Cout + w[:, None] * Cout + co[None, :]
            dyv = tl.load(dy_ptr + dya, mask=mm[:, None] & co_mask[None, :], other=0.0)
            ti = t0 * STRIDE + kk - PAD
            xm = mm & (ti >= 0) & (ti < T_in)
            xa = (b[:, None] * T_in * W * Cin + ti[:, None] * W * Cin + w[:, None] * Cin
                  + ci[None, :])
            xv = tl.load(x_ptr + xa, mask=xm[:, None] & ci_mask[None, :], other=0.0)
            if FUSE_LEAKY_IN:
                xf = xv.to(tl.float32)
                xv = tl.where(xf > 0.0, xf, xf * SLOPE).to(xv.dtype)
            acc = tl.dot(tl.trans(dyv), xv, acc, out_dtype=tl.float32)
        dwa = co[:, None] * (CPG_IN * K) + (ci[None, :] - g * CPG_IN) * K + kk
        tl.atomic_add(dw_ptr + dwa, acc, mask=co_mask[:, None] & ci_mask[None, :])


def _tiles_per_grp(cpg, block):
    return triton.cdiv(cpg, block) if cpg >= block else 1


def conv_gfwd(x, w, stride, pad, bias=None, fuse_leaky_in=False, slope=LRELU_SLOPE,
              need_act=True, cfg=None):
    """fused grouped conv fwd (NHWC)。x [B,T_in,W,Cin] contiguous bf16/fp16；
    w [Cout,Cpg_in,K] 同 dtype contiguous。返回 (pre, act|None)，均 [B,T_out,W,Cout]。"""
    B, T_in, W, Cin = x.shape
    Cout, Cpg_in, K = w.shape
    G = Cin // Cpg_in
    cpg_out = Cout // G
    T_out = (T_in + 2 * pad - K) // stride + 1
    pre = torch.empty((B, T_out, W, Cout), device=x.device, dtype=x.dtype)
    act = torch.empty_like(pre) if need_act else pre
    if cfg is None:
        bco = 16 if cpg_out < 32 else (32 if cpg_out < 64 else 64)
        cfg = dict(BLOCK_M=32, BLOCK_CO=bco,
                   BLOCK_K=max(16, min(64, triton.next_power_of_2(Cpg_in * K))),
                   num_warps=4, num_stages=3)
    tpg = _tiles_per_grp(cpg_out, cfg["BLOCK_CO"])
    grid = (triton.cdiv(B * T_out * W, cfg["BLOCK_M"]), G * tpg)
    bp = bias if bias is not None else w
    _gconv_fwd_kernel[grid](
        x, w, pre, act, bp,
        B, T_in, T_out, W, Cin, Cout,
        CPG_IN=Cpg_in, CPG_OUT=cpg_out,
        K=K, PAD=pad, STRIDE=stride, TILES_PER_GRP=tpg,
        BLOCK_M=cfg["BLOCK_M"], BLOCK_CO=cfg["BLOCK_CO"], BLOCK_K=cfg["BLOCK_K"],
        HAS_BIAS=bias is not None, FUSE_LEAKY_IN=fuse_leaky_in,
        FUSE_LEAKY_OUT=need_act, SLOPE=float(slope),
        num_warps=cfg["num_warps"], num_stages=cfg.get("num_stages", 3))
    return pre, (act if need_act else None)


def conv_gdgrad(dy, w, stride, pad, Cin, T_in, pre=None, slope=LRELU_SLOPE, cfg=None):
    """strided grouped conv input grad。dy [B,T_out,W,Cout]；w [Cout,Cpg_in,K]；
    返回 dx [B,T_in,W,Cin]。pre 非 None 时 epilogue 融合 leaky'(pre)。"""
    B, T_out, W, Cout = dy.shape
    _, Cpg_in, K = w.shape
    G = Cin // Cpg_in
    cpg_out = Cout // G
    dx = torch.empty((B, T_in, W, Cin), device=dy.device, dtype=dy.dtype)
    if cfg is None:
        bci = 16 if Cpg_in < 32 else (32 if Cpg_in < 64 else 64)
        cfg = dict(BLOCK_M=32, BLOCK_CI=bci, BLOCK_K=32, num_warps=4, num_stages=3)
    tpg = _tiles_per_grp(Cpg_in, cfg["BLOCK_CI"])
    nlen_max = (T_in + stride - 1) // stride
    grid = (triton.cdiv(B * nlen_max * W, cfg["BLOCK_M"]), G * tpg, stride)
    pp = pre if pre is not None else dy
    _gconv_dgrad_kernel[grid](
        dy, w, dx, pp,
        B, T_in, T_out, W, Cin, Cout,
        CPG_IN=Cpg_in, CPG_OUT=cpg_out,
        K=K, PAD=pad, STRIDE=stride, TILES_PER_GRP=tpg,
        BLOCK_M=cfg["BLOCK_M"], BLOCK_CI=cfg["BLOCK_CI"], BLOCK_K=cfg["BLOCK_K"],
        FUSE_LEAKY_IN=pre is not None, SLOPE=float(slope),
        num_warps=cfg["num_warps"], num_stages=cfg.get("num_stages", 3))
    return dx


def conv_gwgrad(dy, x_pre, w_shape, stride, pad, fuse_leaky_in=False, slope=LRELU_SLOPE,
                msplit=8, cfg=None):
    """grouped conv weight grad（fp32 atomic 输出）。dy [B,T_out,W,Cout]；
    x_pre [B,T_in,W,Cin]（leaky 前激活或原始输入）；w_shape (Cout, Cpg_in, K)。
    返回 fp32 dw [Cout, Cpg_in, K]。"""
    B, T_out, W, Cout = dy.shape
    Cout2, Cpg_in, K = w_shape
    _, T_in, _, Cin = x_pre.shape
    G = Cin // Cpg_in
    cpg_out = Cout // G
    dw = torch.zeros((Cout, Cpg_in, K), device=dy.device, dtype=torch.float32)
    if cfg is None:
        bci = min(64, max(16, triton.next_power_of_2(Cpg_in)))
        cfg = dict(BLOCK_M=64, BLOCK_CO=16, BLOCK_CI=bci, num_warps=4, num_stages=2)
    tpg = _tiles_per_grp(cpg_out, cfg["BLOCK_CO"])
    n_ci_tiles = triton.cdiv(Cpg_in, cfg["BLOCK_CI"])
    grid = (G * K * tpg * n_ci_tiles, msplit)
    _gconv_wgrad_kernel[grid](
        dy, x_pre, dw,
        B, T_in, T_out, W, Cin, Cout,
        CPG_IN=Cpg_in, CPG_OUT=cpg_out,
        K=K, PAD=pad, STRIDE=stride, TILES_PER_GRP=tpg,
        BLOCK_M=cfg["BLOCK_M"], BLOCK_CO=cfg["BLOCK_CO"], BLOCK_CI=cfg["BLOCK_CI"],
        FUSE_LEAKY_IN=fuse_leaky_in, SLOPE=float(slope), MSPLIT=msplit,
        num_warps=cfg["num_warps"], num_stages=cfg.get("num_stages", 2))
    return dw

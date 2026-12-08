"""Triton fused conv1d kernels for NSF-HiFiGAN ResBlock chains (task-20)。

动机（measure_fusion_ceiling / bench_conv1d_triton 实测，b48/segment-20/bf16）：
decoder resblock 各 stage 内 cudnn 链 conv+leaky+add 中 glue+transpose 占 47-82%；
C<=64 的 memory-bound stage 上 Triton implicit-GEMM conv1d（prologue 融合 leaky、
epilogue 融合 leaky+residual）比 cudnn 链快 1.2-4.9x；C>=256 compute-bound stage 上
持平或略输 cudnn（k3 1.16x / k7 0.85x / k11 ——），因此本模块按 shape 路由：
仅当实测/预估 Triton 占优的形状走 Triton，否则回退原生 cudnn。

数学契约：fp32 accumulate 的 implicit GEMM，K 维按 (ci,kk) 升序累加——与 cudnn
内部顺序不同，bf16 下**不保证逐位**，但同为 fp32 累加的合法舍入重排
（与 cudnn autotune 换算法同级）；ULP 级偏差实测 rel ~2e-3（bf16 本身 8bit 尾数）。
leaky_relu/residual add 为逐元素单舍入 op，融合不改变任何一次舍入顺序——这部分逐位。

训练 backward：dgrad = conv1d(dy∘leaky'(b), rot180(w))，wgrad = gemm-reduction。
详见 ResBlockPairFused。
"""
import torch

from ._compat import _HAS_TRITON

if _HAS_TRITON:
    import triton
    import triton.language as tl
else:  # 与 fused_epilogue 相同的 stub 模式（无 triton 环境可 import）
    class _TritonStub:
        @staticmethod
        def jit(fn=None, **kw):
            return fn if fn is not None else (lambda f: f)
    triton = _TritonStub()
    tl = None

LRELU_SLOPE = 0.1


if _HAS_TRITON:

    @triton.jit
    def _conv1d_fwd_kernel(
        x_ptr, w_ptr, r_ptr, y_ptr, bias_ptr,
        B, C, T,
        DIL: tl.constexpr, PAD: tl.constexpr, K: tl.constexpr,
        BLOCK_T: tl.constexpr, BLOCK_C: tl.constexpr, BLOCK_K: tl.constexpr,
        FUSE_LEAKY_IN: tl.constexpr,   # xin = leaky(x) prologue fusion
        FUSE_RESIDUAL: tl.constexpr,   # y += r epilogue fusion
        FUSE_LEAKY_OUT: tl.constexpr,  # y = leaky(conv_out) epilogue fusion (residual 之后不再加)
        HAS_BIAS: tl.constexpr,
        SLOPE: tl.constexpr,
        ACC_FP16: tl.constexpr,  # fp16 tensor-core 累加（142T 档）；False => fp32 累加
    ):
        """y[b,co,t] = sum_{ci,kk} xin[b,ci,t+kk*DIL-PAD] * w[co,ci,kk]
        (+ r[b,co,t] if FUSE_RESIDUAL)，可选再 leaky。
        xin = leaky(x, SLOPE) if FUSE_LEAKY_IN else x。
        x NCHW contiguous。grid: (t-tiles, B * co-tiles)。"""
        pid_t = tl.program_id(0)
        pid_bc = tl.program_id(1)
        num_co = tl.cdiv(C, BLOCK_C)
        b = pid_bc // num_co
        co0 = (pid_bc % num_co) * BLOCK_C

        t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        co = co0 + tl.arange(0, BLOCK_C)
        t_mask = t < T
        co_mask = co < C

        acc = tl.zeros([BLOCK_C, BLOCK_T], dtype=tl.float16 if ACC_FP16 else tl.float32)
        CK = C * K
        for k0 in range(0, CK, BLOCK_K):
            ck = k0 + tl.arange(0, BLOCK_K)
            ck_mask = ck < CK
            ci = ck // K
            kk = ck % K
            xt_off = t[None, :] + kk[:, None] * DIL - PAD
            xmask = t_mask[None, :] & (xt_off >= 0) & (xt_off < T) & ck_mask[:, None]
            xv = tl.load(x_ptr + b * C * T + ci[:, None] * T + xt_off, mask=xmask, other=0.0)
            if FUSE_LEAKY_IN:
                xf = xv.to(tl.float32)
                xf = tl.where(xf > 0.0, xf, xf * SLOPE)
                xv = xf.to(xv.dtype)
            wv = tl.load(w_ptr + co[:, None] * CK + ck[None, :],
                         mask=co_mask[:, None] & ck_mask[None, :], other=0.0)
            if ACC_FP16:
                acc = tl.dot(wv, xv, acc=acc, out_dtype=tl.float16)
            else:
                acc = tl.dot(wv, xv, acc=acc, out_dtype=tl.float32)
        accf = acc.to(tl.float32)  # epilogue 统一 fp32（fp16-acc 仅影响 GEMM 内部）
        if HAS_BIAS:
            bv = tl.load(bias_ptr + co, mask=co_mask, other=0.0)
            accf = accf + bv.to(tl.float32)[:, None]
        if FUSE_RESIDUAL:
            rv = tl.load(r_ptr + b * C * T + co[:, None] * T + t[None, :],
                         mask=co_mask[:, None] & t_mask[None, :], other=0.0)
            accf = accf + rv.to(tl.float32)
        if FUSE_LEAKY_OUT:
            accf = tl.where(accf > 0.0, accf, accf * SLOPE)
        tl.store(y_ptr + b * C * T + co[:, None] * T + t[None, :],
                 accf.to(y_ptr.dtype.element_ty),
                 mask=co_mask[:, None] & t_mask[None, :])

    @triton.jit
    def _conv1d_dgrad_kernel(
        dy_ptr, w_ptr, dx_ptr,
        B, C, T,
        DIL: tl.constexpr, PAD: tl.constexpr, K: tl.constexpr,
        BLOCK_T: tl.constexpr, BLOCK_C: tl.constexpr, BLOCK_K: tl.constexpr,
        leak_ptr,
        HAS_LEAK: tl.constexpr,  # True: 先对 dy 乘 leaky'(leak_pre)（用 conv 前激活 b 判断符号）
        SLOPE: tl.constexpr,
    ):
        """dx[b,ci,t] = (sum_{co,kk} dy[b,co,t+(PAD-kk*DIL)] * w[co,ci,kk]) * m(t)
        m(t) = leaky'(leak_pre[ci,t]) 在输出位置施加（dL/db = dL/dc ∘ leaky'(b)，逐点）。
        这是 fwd 的转置卷积：dx 在 t 处收集 dy[t + PAD - kk*DIL]。
        注意边界语义：与 fwd 同样的 zero-pad 对偶。grid 同 fwd。"""
        pid_t = tl.program_id(0)
        pid_bc = tl.program_id(1)
        num_co = tl.cdiv(C, BLOCK_C)  # 此处 BLOCK_C 是 ci 方向 tile
        b = pid_bc // num_co
        ci0 = (pid_bc % num_co) * BLOCK_C

        t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        ci = ci0 + tl.arange(0, BLOCK_C)
        t_mask = t < T
        ci_mask = ci < C

        acc = tl.zeros([BLOCK_C, BLOCK_T], dtype=tl.float32)  # dgrad 保守 fp32 累加
        CK = C * K
        for k0 in range(0, CK, BLOCK_K):
            ck = k0 + tl.arange(0, BLOCK_K)
            ck_mask = ck < CK
            co = ck // K
            kk = ck % K
            # dy index: t + PAD - kk*DIL；越界 => 0（zero-pad 对偶）
            dyt_off = t[None, :] + PAD - kk[:, None] * DIL
            dymask = t_mask[None, :] & (dyt_off >= 0) & (dyt_off < T) & ck_mask[:, None]
            dyv = tl.load(dy_ptr + b * C * T + co[:, None] * T + dyt_off, mask=dymask, other=0.0)
            # w[co,ci,kk] -> [BCI, BK] tile
            wv = tl.load(w_ptr + co[None, :] * C * K + ci[:, None] * K + kk[None, :],
                         mask=ci_mask[:, None] & ck_mask[None, :], other=0.0)
            acc = tl.dot(wv, dyv, acc=acc, out_dtype=tl.float32)
        if HAS_LEAK:
            # leaky backward 逐点作用于输出位置 t：dL/db[t] = dL/dc[t] * (b[t]>0?1:slope)
            pv = tl.load(leak_ptr + b * C * T + ci[:, None] * T + t[None, :],
                         mask=ci_mask[:, None] & t_mask[None, :], other=0.0)
            scale = tl.where(pv.to(tl.float32) > 0.0, 1.0, SLOPE)
            acc = acc * scale
        tl.store(dx_ptr + b * C * T + ci[:, None] * T + t[None, :],
                 acc.to(dx_ptr.dtype.element_ty),
                 mask=ci_mask[:, None] & t_mask[None, :])

    @triton.jit
    def _wgrad_kernel(
        dy_ptr, x_ptr, dw_ptr,
        B, C, T,
        DIL: tl.constexpr, PAD: tl.constexpr, K: tl.constexpr,
        BLOCK_T: tl.constexpr, BLOCK_CO: tl.constexpr, BLOCK_CI: tl.constexpr,
        FUSE_LEAKY_IN: tl.constexpr,  # x 为 conv 前激活 b 时需先 leaky
        leak_pre_ptr,                 # leaky backward 用（对 dy 侧）；无用时传 dy
        HAS_LEAK: tl.constexpr,
        SLOPE: tl.constexpr,
        SPLIT: tl.constexpr,          # T 方向 split 数
        SPLIT_B: tl.constexpr,        # B 方向 split 数
    ):
        """dw[co,ci,kk] = sum_{b,t} dyn[b,co,t] * xin[b,ci,t+kk*DIL-PAD]
        dyn = dy 或 dy∘leaky'(pre)；xin = x 或 leaky(x)。
        grid: (co-tile * ci-tile * K 展平, split_t * split_b)——B 和 T 双维切分提 occupancy，
        fp32 atomic_add 汇归约。原子加破坏逐位但 wgrad 归约顺序在 cudnn 内部同样未定义，属同级重排。"""
        pid = tl.program_id(0)
        sp = tl.program_id(1)  # split_t * split_b 组合索引（低 bits = t split）
        num_ci_tiles = tl.cdiv(C, BLOCK_CI)
        num_co_tiles = tl.cdiv(C, BLOCK_CO)
        kk = pid % K
        rest = pid // K
        ci0 = (rest % num_ci_tiles) * BLOCK_CI
        co0 = (rest // num_ci_tiles) * BLOCK_CO

        co = co0 + tl.arange(0, BLOCK_CO)
        ci = ci0 + tl.arange(0, BLOCK_CI)
        co_mask = co < C
        ci_mask = ci < C

        # sp 拆成 (t-split, b-split)
        sp_t = sp % SPLIT
        sp_b = sp // SPLIT
        len_per = tl.cdiv(T, SPLIT)
        t_lo = sp_t * len_per
        t_hi = tl.minimum(t_lo + len_per, T)
        b_per = tl.cdiv(B, SPLIT_B)
        b_lo = sp_b * b_per
        b_hi = tl.minimum(b_lo + b_per, B)

        acc = tl.zeros([BLOCK_CO, BLOCK_CI], dtype=tl.float32)
        for b in range(b_lo, b_hi):
            for t0 in range(t_lo, t_hi, BLOCK_T):
                t = t0 + tl.arange(0, BLOCK_T)
                tm = t < t_hi
                # dy tile [BCO, BT]
                dyv = tl.load(dy_ptr + b * C * T + co[:, None] * T + t[None, :],
                              mask=co_mask[:, None] & tm[None, :], other=0.0)
                if HAS_LEAK:
                    pv = tl.load(leak_pre_ptr + b * C * T + co[:, None] * T + t[None, :],
                                 mask=co_mask[:, None] & tm[None, :], other=0.0)
                    scale = tl.where(pv.to(tl.float32) > 0.0, 1.0, SLOPE)
                    dyv = (dyv.to(tl.float32) * scale).to(dyv.dtype)
                # x tile [BCI, BT] at t+kk*DIL-PAD
                xt = t + kk * DIL - PAD
                xm = (xt >= 0) & (xt < T) & tm
                xv = tl.load(x_ptr + b * C * T + ci[:, None] * T + xt[None, :],
                             mask=ci_mask[:, None] & xm[None, :], other=0.0)
                if FUSE_LEAKY_IN:
                    xf = xv.to(tl.float32)
                    xv = tl.where(xf > 0.0, xf, xf * SLOPE).to(xv.dtype)
                acc += tl.dot(dyv, tl.trans(xv), out_dtype=tl.float32)
        # atomic 累加 dw[co,ci,kk]，flat idx = co*C*K + ci*K + kk
        ptrs = dw_ptr + co[:, None] * C * K + ci[None, :] * K + kk
        tl.atomic_add(ptrs, acc, mask=co_mask[:, None] & ci_mask[None, :])


def _pick_cfg(C, T, K, dtype=None, acc_fp16=False):
    """按 bench_conv1d_triton + tiling sweep 实测最优（3080Ti）。小 C 用大 BLOCK_T。
    fp32 输入 smem 需求翻倍：缩 BLOCK_T/降 stages 防 OutOfResources。
    fp16-acc compute-bound 形状（C>=128）：BT64/BC64/BK64/stages2/warps8 实测最优 43TF。"""
    fp32 = dtype == torch.float32
    if acc_fp16 and C >= 128:
        return dict(BLOCK_T=64, BLOCK_C=64, BLOCK_K=64, num_warps=8, num_stages=2)
    if C <= 16:
        cfg = dict(BLOCK_T=256, BLOCK_C=16, BLOCK_K=64, num_warps=4)
    elif C <= 64:
        cfg = dict(BLOCK_T=64, BLOCK_C=32, BLOCK_K=32, num_warps=4)
    else:
        cfg = dict(BLOCK_T=128, BLOCK_C=32, BLOCK_K=32, num_warps=8)
    if fp32:
        cfg["BLOCK_T"] = min(cfg["BLOCK_T"], 64)
        cfg["num_stages"] = 2
    else:
        cfg["num_stages"] = 3
    return cfg


def conv1d_fused(x, w, dil, pad, residual=None, leaky_in=False, leaky_out=False,
                 slope=LRELU_SLOPE, cfg=None, acc_fp16=False, bias=None):
    """fused conv1d fwd: y = [leaky](conv([leaky](x), w, dil, pad) [+ bias]) [+ residual]。
    x [B,C,T] contiguous bf16/fp16/fp32；w [C,C,K]。bias 可选 [C]（epilogue 融合）。"""
    if not (_HAS_TRITON and x.is_cuda):
        a = torch.nn.functional.leaky_relu(x, slope) if leaky_in else x
        y = torch.nn.functional.conv1d(a, w, bias, 1, pad, dil)
        if residual is not None:
            y = y + residual
        return torch.nn.functional.leaky_relu(y, slope) if leaky_out else y
    if acc_fp16 and x.dtype != torch.float16:
        acc_fp16 = False  # fp16 tensor core 累加仅 fp16 输入有意义；bf16 无此档位
    B, C, T = x.shape
    K = w.shape[2]
    x = x.contiguous()
    w = w.contiguous().to(x.dtype)
    y = torch.empty_like(x)
    if cfg is None:
        cfg = _pick_cfg(C, T, K, x.dtype, acc_fp16=acc_fp16)
    BT, BC, BK = cfg["BLOCK_T"], cfg["BLOCK_C"], cfg["BLOCK_K"]
    rp = residual.contiguous() if residual is not None else x  # dummy ptr when unused
    bp = bias.contiguous().to(x.dtype) if bias is not None else w  # dummy ptr when unused
    grid = (triton.cdiv(T, BT), B * triton.cdiv(C, BC))
    _conv1d_fwd_kernel[grid](
        x, w, rp, y, bp, B, C, T,
        DIL=dil, PAD=pad, K=K,
        BLOCK_T=BT, BLOCK_C=BC, BLOCK_K=BK,
        FUSE_LEAKY_IN=leaky_in, FUSE_RESIDUAL=residual is not None,
        FUSE_LEAKY_OUT=leaky_out, HAS_BIAS=bias is not None,
        SLOPE=float(slope), ACC_FP16=acc_fp16,
        num_warps=cfg["num_warps"], num_stages=cfg.get("num_stages", 3))
    return y


def conv1d_dgrad(dy, w, dil, pad, leak_pre=None, slope=LRELU_SLOPE, cfg=None):
    """conv1d input grad；leak_pre 非 None 时先对 dy 施加 leaky backward（pre 符号判断）。"""
    B, C, T = dy.shape
    K = w.shape[2]
    dy = dy.contiguous()
    w = w.contiguous().to(dy.dtype)
    dx = torch.empty_like(dy)
    if cfg is None:
        cfg = _pick_cfg(C, T, K, dy.dtype)
    BT, BC, BK = cfg["BLOCK_T"], cfg["BLOCK_C"], cfg["BLOCK_K"]
    lp = leak_pre.contiguous() if leak_pre is not None else dy
    grid = (triton.cdiv(T, BT), B * triton.cdiv(C, BC))
    _conv1d_dgrad_kernel[grid](
        dy, w, dx, B, C, T,
        DIL=dil, PAD=pad, K=K,
        BLOCK_T=BT, BLOCK_C=BC, BLOCK_K=BK,
        leak_ptr=lp, HAS_LEAK=leak_pre is not None, SLOPE=float(slope),
        num_warps=cfg["num_warps"], num_stages=cfg.get("num_stages", 3))
    return dx


def conv1d_wgrad(dy, x, K, dil, pad, leaky_in=False, leak_pre=None, slope=LRELU_SLOPE,
                 split=4, split_b=4):
    """conv1d weight grad（fp32 atomic 累加，调用方得 fp32 dw，需自行 cast）。
    dy [B,C,T]（conv 输出梯度）；x [B,C,T]（conv 输入或 leaky 前激活）；返回 [C,C,K] fp32。
    split/split_b: T/B 两个方向的并行切分——小 C 形状下 occupancy 的关键。"""
    B, C, T = dy.shape
    dy = dy.contiguous()
    x = x.contiguous()
    dw = torch.zeros(C, C, K, device=dy.device, dtype=torch.float32)
    BC, BCI, BT = 16, 16, 64
    lp = leak_pre.contiguous() if leak_pre is not None else dy
    grid = (triton.cdiv(C, BC) * triton.cdiv(C, BCI) * K, split * split_b)
    _wgrad_kernel[grid](
        dy, x, dw, B, C, T,
        DIL=dil, PAD=pad, K=K,
        BLOCK_T=BT, BLOCK_CO=BC, BLOCK_CI=BCI,
        FUSE_LEAKY_IN=leaky_in,
        leak_pre_ptr=lp, HAS_LEAK=leak_pre is not None,
        SLOPE=float(slope), SPLIT=split, SPLIT_B=split_b,
        num_warps=4, num_stages=3)
    return dw


# ---------------------------------------------------------------------------
# ResBlock pair fusion (task-20)：x -> leaky -> conv1 -> leaky -> conv2 -> +x
# 训练自定义 autograd：fwd 两个 fused conv（leaky-in prologue / leaky+residual epilogue），
# bwd 三个 fused kernel（dgrad2∘leaky'(b)、wgrad 内联 leaky 重构、dgrad1+residual 加和 epilogue）。
# 数学：与 eager `c2(F.leaky_relu(c1(F.leaky_relu(x)))) + x` 相同的逐元素舍入链，
# conv GEMM 累加顺序与 cudnn 不同（ULP 级，见模块 docstring）。
# ---------------------------------------------------------------------------

if _HAS_TRITON:

    @triton.jit
    def _leaky_mask_kernel(dy_ptr, b_ptr, out_ptr, n, SLOPE: tl.constexpr, BLOCK: tl.constexpr):
        """out = dy * (b>0 ? 1 : SLOPE)，逐元素 bitwise vs torch leaky_relu_backward。"""
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < n
        dy = tl.load(dy_ptr + offs, mask=m, other=0.0)
        b = tl.load(b_ptr + offs, mask=m, other=0.0)
        scale = tl.where(b.to(tl.float32) > 0.0, 1.0, SLOPE)
        tl.store(out_ptr + offs, (dy.to(tl.float32) * scale).to(dy.dtype), mask=m)


def leaky_mask(dy, b, slope=LRELU_SLOPE):
    """fused leaky backward elementwise: dy ∘ leaky'(b)。"""
    dy = dy.contiguous()
    b = b.contiguous()
    out = torch.empty_like(dy)
    if _HAS_TRITON and dy.is_cuda:
        n = dy.numel()
        _leaky_mask_kernel[(triton.cdiv(n, 1024),)](dy, b, out, n, float(slope), BLOCK=1024, num_warps=4)
        return out
    return dy * torch.where(b > 0, torch.ones_like(b), torch.full_like(b, slope))


class ResBlockPairFused(torch.autograd.Function):
    """fused sovits ResBlock 一对 conv：out = conv2(leaky(conv1(leaky(x), w1)), w2) + x。

    forward 保存 x（fp 原始输入）与 b（conv1 输出/leaky 前激活）：
    - c = leaky(b) 从不物化（wgrad2 在加载 b 时内联 leaky 重构，省 1 次显存往返）；
    - a = leaky(x) 不物化（conv1 prologue 融合）。
    """

    @staticmethod
    def forward(ctx, x, w1, w2, dil, pad1, pad2, acc_fp16=False, b1=None, b2=None):
        b = conv1d_fused(x, w1, dil, pad1, leaky_in=True, acc_fp16=acc_fp16, bias=b1)
        y = conv1d_fused(b, w2, 1, pad2, leaky_in=True, residual=x, acc_fp16=acc_fp16, bias=b2)
        ctx.save_for_backward(x, b, w1, w2)
        ctx.dil, ctx.pad1, ctx.pad2 = dil, pad1, pad2
        ctx.has_b1 = b1 is not None
        ctx.has_b2 = b2 is not None
        return y

    @staticmethod
    def backward(ctx, gy):
        import torch.nn.grad as G
        x, b, w1, w2 = ctx.saved_tensors
        dil, pad1, pad2 = ctx.dil, ctx.pad1, ctx.pad2
        # dL/dc = conv2-dgrad(gy) ∘ leaky'(b) —— leaky mask 在输出位置逐点施加（fused triton）
        dc = conv1d_dgrad(gy, w2, 1, pad2, leak_pre=b)
        # wgrad 走 cudnn（实测自写 wgrad reduction 比 cudnn 慢 2-6x；cuDNN wgrad kernels 高效）：
        # dw2 = gy ⊗ leaky(b)—— leaky(b) 需要物化一次给 cudnn（mem-bound 小 pass），
        # 仍比 eager 省：eager 的 c 在 fwd 就已物化+回写，且 cudnn conv 含内部转置。
        c = torch.nn.functional.leaky_relu(b, LRELU_SLOPE)
        dw2 = G.conv1d_weight(c, w2.shape, gy, stride=1, padding=pad2, dilation=1)
        a = torch.nn.functional.leaky_relu(x, LRELU_SLOPE)
        dw1 = G.conv1d_weight(a, w1.shape, dc, stride=1, padding=pad1, dilation=dil)
        # dL/dx = conv1-dgrad(dc) ∘ leaky'(x) + gy（residual 直通支路）
        dx = conv1d_dgrad(dc, w1, dil, pad1, leak_pre=x)
        dx = dx + gy
        db1 = dc.sum(dim=(0, 2)).to(w1.dtype) if ctx.has_b1 else None
        db2 = gy.sum(dim=(0, 2)).to(w2.dtype) if ctx.has_b2 else None
        return dx, dw1.to(w1.dtype), dw2.to(w2.dtype), None, None, None, None, db1, db2


def resblock_pair(x, w1, w2, dil, pad1, pad2, acc_fp16=False, b1=None, b2=None):
    """公开入口：fused resblock conv pair。x [B,C,T] bf16/fp16 contiguous。
    w1: 扩张卷积权重 [C,C,K]（ dilation=dil, padding=pad1 ）；w2: dilation=1。
    输入需 fp16/bf16（fp32 走 eager fallback 保持精确——混合精度训练下不会触发）。
    b1/b2: 可选 bias（epilogue 融合进 conv 输出；backward 用 reduce 求和）。"""
    if not (_HAS_TRITON and x.is_cuda) or x.dtype == torch.float32:
        import torch.nn.functional as F
        a = F.leaky_relu(x, LRELU_SLOPE)
        b = F.conv1d(a, w1, b1, 1, pad1, dil)
        c = F.leaky_relu(b, LRELU_SLOPE)
        return F.conv1d(c, w2, b2, 1, pad2, 1) + x
    return ResBlockPairFused.apply(x, w1, w2, dil, pad1, pad2, acc_fp16, b1, b2)

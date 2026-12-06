"""Composable fused-conv autograd layers for the GAN discriminator chain (task-21)。

结构（每层一个 autograd.Function，图边携带 pre-activation）：
  F_l(xin_edge) -> (pre_out, act_out)
  - xin_edge 是上一层的 pre（l0 为原始波形）
  - 内部数学：xin = leaky(xin_edge)（prologue 融合，l0 除外）；
    pre = conv(xin) + bias；act = leaky(pre)（fm 输出）
  - backward 收到的两个输出梯度正确组合：dpre = g_pre + g_act∘leaky'(pre)，
    输入梯度 dx_edge = dgrad(dpre)∘leaky'(xin_edge)——leaky' 全部融进 kernel。

数学契约见 gdisc_conv.py；bf16 累加重排与 cudnn autotune 同级，逐元素部分逐位。
"""
import torch

from ._compat import _HAS_TRITON
from .gdisc_conv import conv_gfwd, conv_gdgrad, conv_gwgrad, LRELU_SLOPE

if _HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _leaky_combine_kernel(gpre_ptr, gact_ptr, pre_ptr, out_ptr, n,
                              SLOPE: tl.constexpr, BLOCK: tl.constexpr):
        """out = gpre + gact·leaky'(pre)，逐元素 bitwise 等价于 torch 分步计算
        （leaky' 乘法是单舍入，加法单舍入，顺序一致）。"""
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < n
        gp = tl.load(gpre_ptr + offs, mask=m, other=0.0)
        ga = tl.load(gact_ptr + offs, mask=m, other=0.0)
        pv = tl.load(pre_ptr + offs, mask=m, other=0.0)
        scale = tl.where(pv.to(tl.float32) > 0.0, 1.0, SLOPE)
        out = gp.to(tl.float32) + ga.to(tl.float32) * scale
        tl.store(out_ptr + offs, out.to(gpre_ptr.dtype.element_ty), mask=m)

    @triton.jit
    def _leaky_apply_kernel(x_ptr, out_ptr, n, SLOPE: tl.constexpr, BLOCK: tl.constexpr):
        """out = leaky(x)，逐元素 bitwise。"""
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < n
        xv = tl.load(x_ptr + offs, mask=m, other=0.0)
        xf = xv.to(tl.float32)
        out = tl.where(xf > 0.0, xf, xf * SLOPE)
        tl.store(out_ptr + offs, out.to(x_ptr.dtype.element_ty), mask=m)


def leaky_combine(gpre, gact, pre, slope=LRELU_SLOPE):
    """gpre + gact∘leaky'(pre)，单 pass。"""
    out = torch.empty_like(gpre)
    if _HAS_TRITON and gpre.is_cuda:
        n = gpre.numel()
        _leaky_combine_kernel[(triton.cdiv(n, 1024),)](
            gpre, gact, pre, out, n, float(slope), BLOCK=1024, num_warps=4)
        return out
    scale = torch.where(pre > 0, torch.ones_like(pre), torch.full_like(pre, float(slope)))
    return gpre + gact * scale


def leaky_apply(x, slope=LRELU_SLOPE):
    out = torch.empty_like(x)
    if _HAS_TRITON and x.is_cuda:
        n = x.numel()
        _leaky_apply_kernel[(triton.cdiv(n, 1024),)](x, out, n, float(slope), BLOCK=1024, num_warps=4)
        return out
    return torch.nn.functional.leaky_relu(x, slope)


# tile-tuned cfgs（.tmp/tune_fwd.py sweep，3080Ti，B96 bf16，含 act 双写）
_FWD_CFGS = {
    # (cin, cout, k, stride) -> cfg
    (16, 64, 41, 4): dict(BLOCK_M=64, BLOCK_CO=16, BLOCK_K=32, num_warps=8, num_stages=3),
    (64, 256, 41, 4): dict(BLOCK_M=64, BLOCK_CO=32, BLOCK_K=64, num_warps=8, num_stages=2),
    (256, 1024, 41, 4): dict(BLOCK_M=32, BLOCK_CO=16, BLOCK_K=64, num_warps=8, num_stages=2),
    (1024, 1024, 41, 4): dict(BLOCK_M=128, BLOCK_CO=16, BLOCK_K=32, num_warps=4, num_stages=2),
}


class FusedGroupedConv(torch.autograd.Function):
    """grouped conv1d (k41 s4) fused layer：图边携带 pre-activation。
    fwd(xin_edge [B,T,W,Cin] NHWC, wb [Cout,cpg,K] bf16, bias) -> (pre_out, act_out)。
    """

    @staticmethod
    def forward(ctx, xin_edge, wb, bias, stride, pad, apply_leaky_in, fuse_leaky_in_wgrad=True):
        cfg = _FWD_CFGS.get((xin_edge.shape[3], wb.shape[0], wb.shape[2], stride))
        pre, act = conv_gfwd(xin_edge, wb, stride, pad, bias=bias,
                             fuse_leaky_in=apply_leaky_in, need_act=True, cfg=cfg)
        ctx.save_for_backward(xin_edge, pre, wb)
        ctx.stride, ctx.pad, ctx.apply_leaky_in = stride, pad, apply_leaky_in
        ctx.has_bias = bias is not None
        return pre, act

    @staticmethod
    def backward(ctx, g_pre, g_act):
        xin_edge, pre, wb = ctx.saved_tensors
        stride, pad = ctx.stride, ctx.pad
        B, T_out, W, Cout = g_pre.shape
        Cin = xin_edge.shape[3]
        T_in = xin_edge.shape[1]
        if g_act is None:
            dy = g_pre.contiguous()
        else:
            dy = leaky_combine(g_pre.contiguous(), g_act.contiguous(), pre)
        # input grad：dgrad + leaky'(xin_edge) 融合（l0 无 leaky）
        dx = conv_gdgrad(dy, wb, stride, pad, Cin, T_in,
                         pre=xin_edge if ctx.apply_leaky_in else None) \
            if ctx.needs_input_grad[0] else None
        # weight grad：prologue leaky 重构 xin（fp32 atomic 输出）
        dw = conv_gwgrad(dy, xin_edge, wb.shape, stride, pad,
                         fuse_leaky_in=ctx.apply_leaky_in) if ctx.needs_input_grad[1] else None
        if dw is not None:
            # 模拟 autocast conv backward 输出 dtype：bf16 round-trip 后进 weightnorm 链 fp32
            dw = dw.to(wb.dtype).to(torch.float32)
        dbias = None
        if ctx.has_bias and ctx.needs_input_grad[2]:
            dbias = dy.sum(dim=(0, 1, 2)).to(torch.float32)
        return dx, dw, dbias, None, None, None, None


def fused_grouped_conv(xin_edge, wb, bias, stride, pad, apply_leaky_in):
    """公开入口。xin_edge [B,T,W,Cin] NHWC contiguous bf16；wb 归一化后 bf16 权重。
    返回 (pre, act)。调用方负责 weightnorm（见 disc_chain）。"""
    return FusedGroupedConv.apply(xin_edge, wb, bias, stride, pad, apply_leaky_in, True)


class DenseConvCL(torch.autograd.Function):
    """dense conv（cudnn channels_last tensor-core）fused layer，同样图边携带 pre-activation。
    x/pre 逻辑布局 [B,T,W,C] NHWC；内部以 CL-NCHW view 喂 cudnn conv2d（零拷贝重解释）。
    cudnn dense GEMM 在 compute-bound 形状已达 bf16 峰值（实测 74TF/79%），不与其竞争 conv 本身，
    收益来自：无转置、weightnorm 链外提、leaky glue 融合、act/pre 单写。"""

    @staticmethod
    def forward(ctx, xin_edge, xin_act, wb4, bias, stride, pad, apply_leaky_in):
        """xin_edge: 链边 pre（leaky' 符号判定用，l0 为原始输入）；xin_act: conv 实参
        = leaky(xin_edge)（调用方传入——dense 前序层的 fm 输出已物化，直接复用零开销；
        Triton 层不吃此参数，prologue 融合更省）。"""
        import torch.nn.functional as F
        x4 = xin_act.permute(0, 3, 1, 2)  # CL-contiguous view（zero-copy）
        # 权重 layout 不转换：cudnn 对 CL 输入 + 原生权重的 kernel 选择实测同速（probe_dense.py）
        y4 = F.conv2d(x4, wb4, bias, stride=(stride, 1), padding=(pad, 0))
        pre = y4.permute(0, 2, 3, 1)  # [B,T_out,W,Cout] NHWC logical view of CL memory
        act = leaky_apply(pre)  # fm 输出需独立张量（下游 loss 消费）
        ctx.save_for_backward(xin_edge, xin_act, pre, wb4)
        ctx.stride, ctx.pad, ctx.apply_leaky_in = stride, pad, apply_leaky_in
        ctx.has_bias = bias is not None
        return pre, act

    @staticmethod
    def backward(ctx, g_pre, g_act):
        import torch.nn.functional as F
        xin_edge, xin_act, pre, wb4 = ctx.saved_tensors
        stride, pad = ctx.stride, ctx.pad
        if g_act is None:
            dy = g_pre.contiguous()
        else:
            dy = leaky_combine(g_pre.contiguous(), g_act.contiguous(), pre)
        dy4 = dy.permute(0, 3, 1, 2)  # CL view
        x4 = xin_act.permute(0, 3, 1, 2)
        dx = dw = dbias = None
        need_dx = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[2]
        if need_dx or need_dw:
            # memory_format=1 (channels_last)：dx/dw 输出全 CL contiguous，无 cudnn 转置内核
            dx4, dw4, _ = torch.ops.aten.convolution_backward(
                dy4, x4, wb4, None, (stride, 1), (ctx.pad, 0), (1, 1), False, (0, 0), 1,
                [need_dx, need_dw, False])
        if need_dx:
            dxv = dx4.permute(0, 2, 3, 1)  # CL -> NHWC contiguous view
            if ctx.apply_leaky_in:
                # dx_edge = dxv ∘ leaky'(xin_edge)，单 pass（与 torch 分步同序单舍入）
                scale = torch.where(xin_edge > 0, torch.ones_like(xin_edge),
                                    torch.full_like(xin_edge, float(LRELU_SLOPE)))
                dx = dxv * scale
            else:
                dx = dxv
        if need_dw:
            # 梯度形状必须匹配输入 wb4 [Cout,Cin,K,1]；weightnorm 链在外部按该布局回传。
            dw = dw4.to(torch.float32)
        if ctx.has_bias and ctx.needs_input_grad[3]:
            dbias = dy.sum(dim=(0, 1, 2)).to(torch.float32)
        return dx, None, dw, dbias, None, None, None


def dense_conv_cl(xin_edge, xin_act, wb4, bias, stride, pad, apply_leaky_in):
    """xin_act = conv 实参（=leaky(xin_edge)，通常就是前层 fm 输出）。返回 (pre, act)。"""
    return DenseConvCL.apply(xin_edge, xin_act, wb4, bias, stride, pad, apply_leaky_in)

"""Fused discriminator chain integration (task-21)。

把 sovits/RVC 共享的 DiscriminatorS / DiscriminatorP 整条 conv 链替换为 NHWC-native
融合实现：grouped conv 走 Triton implicit-GEMM（gdisc_conv），dense conv 走 cudnn
channels_last tensor-core（disc_layers），weight_norm 以 torch._weight_norm 在 Function
外计算（梯度自动流回 v/g，与 eager 同一算子），leaky/bias 全部融合。

数值契约：与 eager autocast 的差异仅为 GEMM 累加顺序重排（cudnn autotune 同级）+
glue 合并顺序的 1ulp 级差异；300-step loss 轨迹为统计门禁（同 task-3/20）。

布局：逻辑张量全 [B,T,W,C] NHWC（conv1d 时 W=1）。fm 输出形状与 eager 不同
（eager 为 NCHW）——fmap 元素只被 feature_match_loss 逐元素 L1 消费，形状无关；
logits 输出经 flatten 后形状相同（元素序不同，mse/均值归约不受影响——统计等价，
不逐位，已在契约内）。
"""
import torch
import torch.nn.functional as F

from ._compat import _HAS_TRITON
from .disc_layers import fused_grouped_conv, dense_conv_cl

LRELU_SLOPE = 0.1

# grouped conv（k41 s4）layer 规格：(cin, cout, k, stride, pad) — disc-S l1-l4
_GROUPED_SPECS = {(41, 4)}


def _wn_train(conv):
    """weight_norm 归一化权重（torch._weight_norm 与模块 forward 同一算子，梯度回 v/g）。
    未包 weight_norm 时直接取 weight。"""
    g = getattr(conv, "weight_g", None)
    v = getattr(conv, "weight_v", None)
    if g is None or v is None:
        return conv.weight
    return torch._weight_norm(v, g, 0)


def _conv_is_grouped(conv):
    return conv.groups > 1 or (conv.kernel_size[0], conv.stride[0]) in _GROUPED_SPECS


def _use_triton_layer(conv, cin, cout):
    """per-layer 路由：grouped k41 s4 全 Triton；dense 大通道 compute-bound 走 cudnn-CL。
    grouped fwd 在 l4（cpg 4/4 padding waste 重）输 cudnn——但 cudnn grouped 无 CL 路径，
    bwd 赢 2.3x+，仍走 Triton（bw 是收益主体）。l0/conv_post 等小 dense 层 cudnn。"""
    return conv.groups > 1


def _run_chain_fused(convs, conv_post, x_nhwc):
    """x_nhwc [B,T,W,Cin] contiguous bf16。convs: weight_norm'd conv ModuleList（1d 语义）。
    返回 (logits_pre_flattened, fm_list)。fm 元素 NHWC 布局。"""
    fm = []
    edge = x_nhwc
    edge_act = x_nhwc  # l0 输入为原始波形（无前置 leaky）
    first = True
    for conv in convs:
        k = conv.kernel_size[0]
        stride = conv.stride[0]
        pad = conv.padding[0]
        wn = _wn_train(conv)  # fp32 [Cout,Cin,K]，autograd 边在 Function 外
        apply_leaky_in = not first
        if conv.groups > 1 or (k == 41 and stride == 4) or conv.in_channels <= 16:
            bias32 = conv.bias.to(torch.float32) if conv.bias is not None else None
            # grouped or 小通道 conv：Triton fused kernel（权重原生 [Cout,Cin,K] 本就 contiguous）
            wb = wn.to(edge.dtype)  # cast 输出 contiguous（torch 保证 elementwise cast 输出连续）
            pre, act = fused_grouped_conv(edge, wb, bias32, stride, pad, apply_leaky_in)
        else:
            # dense compute-bound：cudnn channels_last（权重无需 CL 转换，见 probe_dense.py）
            # conv 实参直接复用前层 fm 输出（=leaky(edge)，已物化）——零额外 pass
            wb4 = wn.to(edge.dtype).unsqueeze(-1)  # [Cout,Cin,K,1] view，contiguous
            biasb = conv.bias.to(edge.dtype) if conv.bias is not None else None
            pre, act = dense_conv_cl(edge, edge_act, wb4, biasb, stride, pad, apply_leaky_in)
        fm.append(act)
        edge = pre
        edge_act = act
        first = False
    # conv_post：dense 小核
    k = conv_post.kernel_size[0]
    wn = _wn_train(conv_post)
    wb4 = wn.to(edge.dtype).unsqueeze(-1)
    pre, act = dense_conv_cl(edge, edge_act, wb4,
                             conv_post.bias.to(edge.dtype) if conv_post.bias is not None else None,
                             conv_post.stride[0], conv_post.padding[0], True)
    fm.append(pre)  # eager 把 conv_post 输出（无 leaky）加入 fm
    return pre, fm


def disc_s_fused_forward(self, x):
    """DiscriminatorS.forward 替换实现。x [B,1,T] NCHW（训练态 bf16 autocast 输入 fp32 波形）。
    返回 (flattened_logits, fm) 与 eager 相同的消费契约。"""
    _adt = torch.get_autocast_dtype("cuda")
    if not (_HAS_TRITON and x.is_cuda and torch.is_autocast_enabled()
            and _adt in (torch.bfloat16, torch.float16)):
        return _disc_s_eager(self, x)
    B, C, T = x.shape
    # autocast 语义：conv 输入在算子内转半精度——链首 cast 与之逐位一致
    xn = x.permute(0, 2, 1).reshape(B, T, 1, C).contiguous().to(_adt)
    pre, fm = _run_chain_fused(self.convs, self.conv_post, xn)
    logits = pre.permute(0, 3, 1, 2).reshape(B, -1)
    return logits, fm


def disc_p_fused_forward(self, x):
    """DiscriminatorP.forward 替换实现。reflect-pad + reshape 语义与 eager 一致；
    W 维 ride-along 进 NHWC conv1d 等价形式。"""
    _adt = torch.get_autocast_dtype("cuda")
    if not (_HAS_TRITON and x.is_cuda and torch.is_autocast_enabled()
            and _adt in (torch.bfloat16, torch.float16)):
        return _disc_p_eager(self, x)
    B, C, T = x.shape
    period = self.period
    if T % period != 0:
        n_pad = period - T % period
        x = F.pad(x, (0, n_pad), "reflect")
        T = T + n_pad
    # [B,C,T] -> [B,H,W] with C=1：reshape 语义 b,h,w = t//period, t%period
    xr = x.reshape(B, T // period, period)  # [B,H,W]（C=1 已折叠）
    # conv 的 H 维 padding 为补零（kernel/cudnn padding 参数处理）；reflect 只是重排初值
    xn = xr.unsqueeze(-1).contiguous().to(_adt)  # [B,H,W,1] NHWC logical
    convs4d = self.convs  # Conv2d list；权重视为 1d k=kh
    pre, fm = _run_chain_fused_2d(convs4d, self.conv_post, xn, period)
    logits = pre.permute(0, 3, 1, 2).reshape(B, -1)
    return logits, fm


def _run_chain_fused_2d(convs, conv_post, x_nhwc, period):
    """disc-P 变体：conv 为 nn.Conv2d(kh,1)。kernel/stride/pad 取 H 维。"""
    fm = []
    edge = x_nhwc
    edge_act = x_nhwc
    first = True
    for conv in convs:
        k = conv.kernel_size[0]
        stride = conv.stride[0]
        pad = conv.padding[0]
        wn = _wn_train(conv)[:, :, :, 0]  # [Cout,Cin,K]
        apply_leaky_in = not first
        # disc-P 全 dense：全走 cudnn-CL（权重免 CL 转换）
        wb4 = wn.to(edge.dtype).unsqueeze(-1)
        pre, act = dense_conv_cl(edge, edge_act, wb4,
                                 conv.bias.to(edge.dtype) if conv.bias is not None else None,
                                 stride, pad, apply_leaky_in)
        fm.append(act)
        edge = pre
        edge_act = act
        first = False
    k = conv_post.kernel_size[0]
    wn = _wn_train(conv_post)[:, :, :, 0]
    wb4 = wn.to(edge.dtype).unsqueeze(-1)
    pre, act = dense_conv_cl(edge, edge_act, wb4,
                             conv_post.bias.to(edge.dtype) if conv_post.bias is not None else None,
                             conv_post.stride[0], conv_post.padding[0], True)
    fm.append(pre)
    return pre, fm


def _disc_s_eager(self, x):
    fmap = []
    for l in self.convs:
        x = F.leaky_relu(l(x), LRELU_SLOPE)
        fmap.append(x)
    x = self.conv_post(x)
    fmap.append(x)
    return torch.flatten(x, 1, -1), fmap


def _disc_p_eager(self, x):
    fmap = []
    b, c, t = x.shape
    period = self.period
    if t % period != 0:
        x = F.pad(x, (0, (n_pad := period - t % period)), "reflect")
        t += n_pad
    x = x.view(b, c, t // period, period)
    for l in self.convs:
        x = F.leaky_relu(l(x), LRELU_SLOPE)
        fmap.append(x)
    x = self.conv_post(x)
    fmap.append(x)
    return torch.flatten(x, 1, -1), fmap


def install_fused_discriminator(disc_module):
    """给 MultiPeriodDiscriminator 安装融合路径（monkeypatch 各子判别器 forward）。
    非 autocast/fp32/triton 缺失时各 forward 自动回退 eager 实现（行为不变）。"""
    from ..backends.sovits.model import DiscriminatorS, DiscriminatorP
    count = 0
    for d in disc_module.discriminators:
        if isinstance(d, DiscriminatorS):
            d.forward = lambda x, _d=d: disc_s_fused_forward(_d, x)
            count += 1
        elif isinstance(d, DiscriminatorP):
            d.forward = lambda x, _d=d: disc_p_fused_forward(_d, x)
            count += 1
    return count

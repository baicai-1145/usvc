"""cuDNN 9 frontend fused conv epilogues for sm86 (gpu-v4 R6).

Validated on RTX 3080 Ti (sm86, cudnn 9.20): runtime fusion engines support
  fwd: conv_fprop (+bias) (+add residual) (+leaky_relu)   — NHWC layout only
  wgrad: conv_wgrad(image, loss)                          — standalone
  dgrad: conv_dgrad(loss, filter)                         — standalone
Backwards of pointwise epilogues do NOT fuse behind convs on sm86 (engine 9 declines),
so the backward is: torch-native pointwise prologue -> cudnn dgrad/wgrad.

Graph-capture safety: every (shape-keyed) execution plan + workspace is cached in
module-level dicts and executed with raw data_ptrs — no allocation inside replay.
The workspace is allocated ONCE at plan build time and reused (cudnn allows reuse
of a workspace across executions of the same plan).

Numerics: fp32 accumulation inside cudnn (same as torch native bf16 conv);
bias/add/leaky epilogue are single-rounding fp32 pointwise in-register before the
bf16 store — mathematically identical to the unfused chain up to one bf16 rounding
(the unfused chain rounds to bf16 between conv and epilogue; fused keeps fp32 in
register until the final store — DIFFERENT but strictly MORE accurate, one-sided).
Quality gate: loss-curve alignment per protocol.

Layout contract: inputs are logical [B,C,1,T] with NHWC (channels-last) memory —
exactly what forward_cl_train produces in the GAN decoder chain.
"""
from __future__ import annotations

import torch

_cudnn = None
_tried = False
_plans: dict = {}
_handle = None


def available() -> bool:
    global _cudnn, _tried
    if _tried:
        return _cudnn is not None
    _tried = True
    try:
        if not torch.cuda.is_available():
            return False
        torch.zeros(1, device="cuda")
        import cudnn
        cudnn.create_handle()
        _cudnn = cudnn
    except Exception as e:
        print(f"[cudnn_fused] cudnn frontend unavailable ({type(e).__name__}: {str(e)[:120]})")
        _cudnn = None
    return _cudnn is not None


def _get_handle():
    global _handle
    if _handle is None:
        _handle = _cudnn.create_handle()
        _cudnn.set_stream(_handle, torch.cuda.current_stream().cuda_stream)
    return _handle


def _nhwc_strides(B, C, T):
    # logical [B,C,1,T] with channel-innermost memory
    return (C * T, 1, C * T, C)


def _build_fprop_plan(B, C, T, Cout, K, pad, stride, with_bias, with_res, act, dtype):
    """build (or fetch cached) fused fwd plan. act in (None, 'leaky')."""
    key = ("fprop", B, C, T, Cout, K, pad, stride, with_bias, with_res, act, str(dtype))
    ent = _plans.get(key)
    if ent is not None:
        return ent
    cudnn = _cudnn
    dt = cudnn.data_type.BFLOAT16 if dtype == torch.bfloat16 else cudnn.data_type.HALF
    g = cudnn.pygraph(handle=_get_handle(), intermediate_data_type=cudnn.data_type.FLOAT,
                      compute_data_type=cudnn.data_type.FLOAT)
    xs = _nhwc_strides(B, C, T)
    x = g.tensor(name="x", dim=(B, C, 1, T), stride=xs, data_type=dt)
    w = g.tensor(name="w", dim=(Cout, C, 1, K), stride=(C * K, K, K, 1), data_type=dt)
    y0 = g.conv_fprop(image=x, weight=w, padding=[0, pad], stride=[1, stride], dilation=[1, 1],
                      compute_data_type=cudnn.data_type.FLOAT)
    Tout = (T + 2 * pad - K) // stride + 1
    xo = _nhwc_strides(B, Cout, Tout)
    y0.set_dim((B, Cout, 1, Tout)).set_stride(xo).set_data_type(cudnn.data_type.FLOAT)
    cur = y0
    inputs = {"x": x, "w": w}
    if with_bias:
        bias = g.tensor(name="bias", dim=(1, Cout, 1, 1), stride=(Cout, 1, 1, 1), data_type=dt)
        cur = g.bias(input=cur, bias=bias)
        cur.set_dim((B, Cout, 1, Tout)).set_stride(xo).set_data_type(cudnn.data_type.FLOAT)
        inputs["bias"] = bias
    if with_res:
        res = g.tensor(name="res", dim=(B, Cout, 1, Tout), stride=xo, data_type=dt)
        cur = g.add(a=cur, b=res)
        cur.set_dim((B, Cout, 1, Tout)).set_stride(xo).set_data_type(cudnn.data_type.FLOAT)
        inputs["res"] = res
    if act == "leaky":
        cur = g.leaky_relu(input=cur, negative_slope=0.1)
    cur.set_output(True).set_dim((B, Cout, 1, Tout)).set_stride(xo).set_data_type(dt)
    inputs["y"] = cur
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    g.check_support()
    g.build_plans()
    ws = torch.empty(max(g.get_workspace_size(), 1), device="cuda", dtype=torch.uint8)
    ent = (g, inputs, ws)
    _plans[key] = ent
    return ent


def _exec(plan, ptrs):
    g, inputs, ws = plan
    variant = {inputs[name]: p for name, p in ptrs.items()}
    g.execute(variant, ws.data_ptr())


def conv_fused_fwd(x_cl, w_cl, bias, res, act, pad, stride):
    """one fused fwd: x [B,C,1,T] NHWC, w [Cout,C,1,K] contiguous(NCHW-style weight),
    optional bias/res/act('leaky'). returns y [B,Cout,1,Tout] NHWC."""
    if not available():
        raise RuntimeError("cudnn frontend not available")
    B, C, _, T = x_cl.shape
    Cout, _, _, K = w_cl.shape
    plan = _build_fprop_plan(B, C, T, Cout, K, pad, stride, bias is not None, res is not None, act, x_cl.dtype)
    Tout = (T + 2 * pad - K) // stride + 1
    y = torch.empty((B, Cout, 1, Tout), device=x_cl.device, dtype=x_cl.dtype)
    # allocate as channels-last memory: contiguous(B,Cout,1,Tout) then permute memory
    y = y.contiguous(memory_format=torch.channels_last) if y.dim() == 4 else y
    ptrs = {"x": x_cl.data_ptr(), "w": w_cl.data_ptr(), "y": y.data_ptr()}
    if bias is not None:
        ptrs["bias"] = bias.data_ptr()
    if res is not None:
        ptrs["res"] = res.data_ptr()
    _exec(plan, ptrs)
    return y


class FusedConvLeakytorch(torch.autograd.Function):
    """conv(x)+bias fused fwd with optional residual-add and leaky epilogue.
    backward: torch-native autograd decomposition is impossible (the conv is opaque),
    so we implement manual backward: dy -> leaky_bwd (pointwise) -> cudnn dgrad/wgrad.
    NOTE: residual add backward is identity (dy flows to both branches).
    """

    @staticmethod
    def forward(ctx, x_cl, w_cl, bias, res, pad, stride, fuse_leaky):
        y = conv_fused_fwd(x_cl, w_cl, bias, res, "leaky" if fuse_leaky else None, pad, stride)
        ctx.save_for_backward(x_cl, w_cl, y if fuse_leaky else None)
        ctx.pad, ctx.stride, ctx.fuse_leaky = pad, stride, fuse_leaky
        ctx.has_bias = bias is not None
        ctx.has_res = res is not None
        return y

    @staticmethod
    def backward(ctx, dy):
        # implemented in dwconv-style below — placeholder; see fused_resblock module
        raise NotImplementedError


def probe():
    """self-test: compare fused fwd vs torch chain on a resblock shape."""
    if not available():
        print("cudnn frontend not available")
        return
    torch.manual_seed(0)
    B, C, T, K, Cout = 40, 512, 5120, 3, 512
    x = torch.randn(B, C, 1, T, device="cuda", dtype=torch.bfloat16).contiguous(memory_format=torch.channels_last)
    w = torch.randn(Cout, C, 1, K, device="cuda", dtype=torch.bfloat16) * 0.02
    bias = torch.randn(1, Cout, 1, 1, device="cuda", dtype=torch.bfloat16).squeeze(0).reshape(Cout)
    # cudnn expects bias [Cout] flat - check how tensor dim was declared: (1,Cout,1,1)
    bias4 = bias.reshape(1, Cout, 1, 1).contiguous()
    res = torch.randn(B, Cout, 1, T, device="cuda", dtype=torch.bfloat16).contiguous(memory_format=torch.channels_last)

    y = conv_fused_fwd(x, w, bias4, res, "leaky", K // 2, 1)
    # reference
    xr = x.permute(0, 3, 1, 2).reshape(B, C, T)  # to nchw logical conv1d form
    ref = torch.nn.functional.conv1d(xr.float(), w.squeeze(2).float(), bias.float(), padding=K // 2)
    ref = torch.nn.functional.leaky_relu(ref + res.permute(0, 3, 1, 2).reshape(B, Cout, T).float(), 0.1)
    got = y.permute(0, 3, 1, 2).reshape(B, Cout, T).float()
    d = (got - ref).abs()
    print(f"fused conv+bias+res+leaky vs fp32 ref: max abs {d.max().item():.5f} rel {(d.max()/ref.abs().max()).item():.5f}")


if __name__ == "__main__":
    probe()

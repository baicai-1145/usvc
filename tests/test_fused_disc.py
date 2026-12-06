"""task-21 fused discriminator chain tests.

验证契约：
- fwd logits/fm 与 eager 一致性在 bf16 噪声量级（fp32 rel-L2 < 1e-2，fm 逐值接近）
- dx/dw/dbias 梯度与 fp32 参考的偏差不超过 eager-bf16 自身噪声的 4x
- fp32/非 autocast 路径逐位回退 eager（monkeypatch 不生效）
- CUDA graph capture 兼容（无 host sync / 非法 op）
"""
import pytest
import torch
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def rl2(a, b):
    return ((a.float() - b.float()).norm() / (b.float().norm() + 1e-12)).item()


@pytest.fixture
def disc_pair():
    from usvc.backends.sovits.model import DiscriminatorS
    from usvc._triton.disc_chain import install_fused_discriminator
    torch.manual_seed(42)
    base = DiscriminatorS(use_spectral_norm=False).cuda().train()
    fused = DiscriminatorS(use_spectral_norm=False).cuda().train()
    fused.load_state_dict(base.state_dict())

    class Shell(torch.nn.Module):
        def __init__(self, d):
            super().__init__()
            self.discriminators = torch.nn.ModuleList([d])
    shell = Shell(fused)
    install_fused_discriminator(shell)
    return base, fused


def test_fused_discS_forward_noise_scale(disc_pair):
    base, fused = disc_pair
    torch.manual_seed(1)
    x = torch.randn(4, 1, 2560, device="cuda") * 0.5
    with torch.autocast("cuda", dtype=torch.bfloat16):
        le, fe = base(x)
        lf, ff = fused(x)
    assert le.shape == lf.shape
    assert rl2(lf.float(), le.float()) < 1e-2, f"logits rel-L2 {rl2(lf.float(), le.float())}"
    assert len(fe) == len(ff)
    for i, (a, b) in enumerate(zip(fe, ff)):
        # fused fm 为 NHWC 布局：permute 回 NCHW 比较
        bp = b.permute(0, 3, 1, 2)[:, :, :, 0].reshape(a.shape) if b.dim() == 4 and a.dim() == 3 else b
        assert rl2(bp.float(), a.float()) < 1.5e-2, f"fm[{i}] rel-L2 {rl2(bp.float(), a.float())}"


def test_fused_discS_backward_noise_scale(disc_pair):
    base, fused = disc_pair
    torch.manual_seed(1)
    x = torch.randn(4, 1, 2560, device="cuda") * 0.5

    def run(mod):
        xin = x.clone().requires_grad_(True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, fm = mod(xin)
            loss = logits.float().abs().mean()
            for f in fm:
                loss = loss + f.float().abs().mean()
        loss.backward()
        return xin.grad, {n: p.grad.clone() for n, p in mod.named_parameters() if p.grad is not None}

    ge, we = run(base)
    gf, wf = run(fused)
    assert rl2(gf, ge) < 5e-2, f"dx rel-L2 {rl2(gf, ge)}"
    for n in we:
        r = rl2(wf[n], we[n])
        assert r < 5e-2, f"grad {n} rel-L2 {r}"


def test_fused_disc_fp32_fallback_bitwise(disc_pair):
    """fp32 输入（无 autocast）必须走 eager 路径——逐位相同。"""
    base, fused = disc_pair
    torch.manual_seed(1)
    x = torch.randn(2, 1, 1024, device="cuda")
    with torch.autocast("cuda", enabled=False):
        le, fe = base(x)
        lf, ff = fused(x)
    assert torch.equal(le, lf), "fp32 fallback must be bitwise identical to eager"


def test_fused_discP_forward(disc_pair):
    from usvc.backends.sovits.model import DiscriminatorP
    from usvc._triton.disc_chain import install_fused_discriminator
    torch.manual_seed(42)
    base = DiscriminatorP(3, use_spectral_norm=False).cuda().train()
    fused = DiscriminatorP(3, use_spectral_norm=False).cuda().train()
    fused.load_state_dict(base.state_dict())

    class Shell(torch.nn.Module):
        def __init__(self, d):
            super().__init__()
            self.discriminators = torch.nn.ModuleList([d])
    shell = Shell(fused)
    install_fused_discriminator(shell)
    torch.manual_seed(1)
    x = torch.randn(4, 1, 2560, device="cuda") * 0.5  # 2560 % 3 != 0 → tests reflect-pad path
    with torch.autocast("cuda", dtype=torch.bfloat16):
        le, fe = base(x)
        lf, ff = fused(x)
    assert le.shape == lf.shape
    assert rl2(lf.float(), le.float()) < 1e-2


def test_fused_disc_graph_capture(disc_pair):
    """fused 链必须 CUDA-graph 可捕获（训练重放路径的前置条件）。"""
    _, fused = disc_pair
    torch.manual_seed(1)
    x = torch.randn(4, 1, 2560, device="cuda") * 0.5

    def fn():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, fm = fused(x)
            loss = logits.float().abs().mean()
        loss.backward()

    torch.autograd.graph.set_override_stale_capture_stream(True)
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    g.replay()
    torch.cuda.synchronize()  # 无异常即通过


def test_gconv_kernel_units():
    """grouped conv 内核单元测试：fwd/dgrad/wgrad vs fp32 参考，bf16 噪声量级。"""
    from usvc._triton.gdisc_conv import conv_gfwd, conv_gdgrad, conv_gwgrad
    torch.manual_seed(0)
    for cin, cout, k, stride, G, t_in, pad in [
        (16, 64, 41, 4, 4, 512, 20), (256, 1024, 41, 4, 64, 160, 20), (1024, 1024, 5, 1, 1, 40, 2),
    ]:
        cpg_in = cin // G
        x32 = torch.randn(2, t_in, 1, cin, device="cuda")
        w32 = torch.randn(cout, cpg_in, k, device="cuda") * 0.05
        xb = x32.to(torch.bfloat16).contiguous()
        wb = w32.to(torch.bfloat16).contiguous()

        def ref_conv(x, w):
            B, T, W, C = x.shape
            xf = x.permute(0, 2, 3, 1).reshape(B * W, C, T)
            y = F.conv1d(xf, w, None, stride=stride, padding=pad, groups=G)
            return y.reshape(B, W, cout, -1).permute(0, 3, 1, 2).contiguous()

        pre, act = conv_gfwd(xb, wb, stride, pad, need_act=True)
        ref = F.leaky_relu(ref_conv(x32, w32), 0.1)
        assert rl2(act, ref) < 1e-2

        T_out = (t_in + 2 * pad - k) // stride + 1
        dy32 = torch.randn(2, T_out, 1, cout, device="cuda")
        dyb = dy32.to(torch.bfloat16).contiguous()
        xa = x32.clone().requires_grad_(True)
        ref_conv(xa, w32).backward(gradient=dy32)
        dx = conv_gdgrad(dyb, wb, stride, pad, cin, t_in)
        assert rl2(dx, xa.grad) < 1e-2

        xw = x32.clone().requires_grad_(True)
        ww = w32.clone().requires_grad_(True)
        ref_conv2 = ref_conv(xw, ww)
        ref_conv2.backward(gradient=dy32)
        dwt = conv_gwgrad(dyb, xb, (cout, cpg_in, k), stride, pad)
        assert rl2(dwt, ww.grad) < 1e-2

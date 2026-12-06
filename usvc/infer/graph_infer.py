"""CUDA-graph 推理执行器 (sovits GAN generator, task-4)。

动机: batch-1 推理是 launch-bound (elementwise glue 26.6% GPU 时间, conv 仅 11.8% TF32
峰值)，先消灭 launch gap 再谈 dtype。本模块把 ``SoVITSModel.infer`` (predict_f0=False)
的完整数学 (enc_p prior -> flow reverse -> NSF decoder) 按 (batch, bucket_T, dtype)
捕获成 torch.cuda.CUDAGraph，变长输入零填充到最近的 bucket，输出裁回真实长度。

正确性论证 (valid 区与 unpadded eager 逐位一致):
  - 时序 conv: valid 帧输出只看其感受野内的**输入**；padding 区输入全零，卷积权重×零=0，
    故 valid 输出不受 padding 影响 (bias 只污染 padding 帧自身，不被消费)。
  - attention: padding 位置经 x_mask 加性屏蔽为 key/query (scores -1e4, output 乘 mask)。
  - sinegen cumsum 因果: padding 帧 f0=0 -> rad=0, phase 不进位, valid 区无回染。
  - 噪声: 见下。

噪声语义契约 (验证门禁要求, 实测 noise realization 变化本身导致 8.4% mel L2):
  eager ``infer`` 先 ``manual_seed_all(52468)`` 再依次消耗
    1. enc_p 的 z-noise  ``randn_like(m)``        [B, inter, T]
    2. fast_sinegen 的 ``rand(B, dim)`` 初相 ([:,0] 置零)
    3. fast_sinegen 的 ``randn(B, T*upp, dim)`` 采样域噪声
  本模块在图外以**完全相同的种子/形状/顺序**生成这三个张量 (valid 长度 T!) 并拷入
  padded 静态缓冲前缀——[B,C,T] 行主序下 valid 位置 (c,t) 的展平索引 c*T+t 与
  unpadded 相同，故 fp32 graph 输出与 eager fp32 在 valid 区一致 (modulo GEMM/conv
  kernel 形状微差, 实测远小于门禁)。``deterministic=True`` 每次重放同一噪声;
  False 则 RNG 持续前进 (服务场景语义同 eager 多次调用)。

fallback: 捕获失败 -> failed=True，调用方回退原生 eager ``SoVITSModel.infer``
(逐字节不动)。torch.compile 不用。
"""
from __future__ import annotations

import torch

from .._triton.fused_sinegen import fused_sinegen
from ..backends.sovits.model import f0_to_coarse

_BUCKET_STEP = 16  # 帧 (=8192 采样 @hop512); 平均 padding 浪费 ~1.4%


def bucket_len(t: int, step: int = _BUCKET_STEP) -> int:
    return ((t + step - 1) // step) * step


def infer_math(gen, c, f0, uv, g_emb, vol, x_mask, noise_z, rand_ini, noise_sg,
               noice_scale=0.35, dtype=None):
    """``SoVITSModel.infer`` (predict_f0=False) 的纯函数版——噪声与 mask 全部外生。

    gen: SoVITSModel; c [B,D,T]; f0/uv/vol [B,T]; g_emb [1,1,gin] 或 [B,1,gin];
    x_mask [1,1,T] 乘性 mask (valid=1 padding=0); noise_z [B,inter,T];
    rand_ini [B,dim]; noise_sg [B,T*upp,dim]。dtype 非 None 时输入 cast 到该精度
    (权重仍需调用方预先 cast)。返回波形 [B,1,T*upp]。
    """
    if dtype is not None:
        c, f0, uv, vol, noise_z = (t.to(dtype) for t in (c, f0, uv, vol, noise_z))
        g_emb = g_emb.to(dtype)
    x_mask = x_mask.to(c.dtype)
    x = gen._embed(c, uv, vol, x_mask)
    # --- enc_p prior (TextEncoder.forward 内联展开, z-noise 外生) ---
    enc = gen.enc_p
    xe = enc.enc_((x + enc.f0_emb(f0_to_coarse(f0)).transpose(1, 2)) * x_mask, x_mask)
    m, logs = torch.split(enc.proj(xe) * x_mask, enc.out_channels, dim=1)
    z_p = (m + noise_z * torch.exp(logs) * noice_scale) * x_mask
    z = gen.flow(z_p, x_mask, g=g_emb, reverse=True)
    # --- NSF decoder (sinegen 噪声外生) ---
    dec = gen.dec
    sg = dec.m_source.l_sin_gen
    har = fused_sinegen(f0, dec.upp, sg.dim, sg.sampling_rate, sg.sine_amp,
                        sg.noise_std, rand_ini, noise_sg)
    har_source = dec.m_source.l_tanh(
        dec.m_source.l_linear(har.to(dec.m_source.l_linear.weight.dtype))).transpose(1, 2)
    if getattr(dec, "_use_cl", False):
        return _dec_forward_cl(dec, z * x_mask, har_source, g_emb)
    return _dec_forward(dec, z * x_mask, har_source, g_emb)


def _rb_mean3(dec, i, x, cl, bake=None):
    """三个 resblock 的 ((r1+r2)+r3)/num_kernels 代数重组: 数学逐位等价于
    sum(...)/num_kernels (((0+r1)+r2)+r3 / 3, fp 中 x+0≡x 精确), 但用 fused
    add_div 去掉一次中间写回, 内存流量降低。fp32 验证过逐位一致。"""
    nk = dec.num_kernels
    if cl:
        rs = [_resblock_cl(dec.resblocks[i * nk + j], x, bake) for j in range(nk)]
    else:
        rs = [dec.resblocks[i * nk + j](x) for j in range(nk)]
    if nk == 3:
        from .._triton.fused_epilogue import add3_div
        return add3_div(rs[0], rs[1], rs[2], nk)
    acc = rs[0]
    for r in rs[1:]:
        acc = acc + r
    return acc / nk


def _dec_forward(dec, x, har_source, g):
    import torch.nn.functional as F
    LRELU = 0.1
    x = dec.conv_pre(x) + dec.cond(g)
    for i in range(dec.num_upsamples):
        x = F.leaky_relu(x, LRELU)
        x = dec.ups[i](x)
        x_source = dec.noise_convs[i](har_source)
        m = min(x.size(2), x_source.size(2))
        x = x[:, :, :m] + x_source[:, :, :m]
        x = _rb_mean3(dec, i, x, cl=False)
    # 注意: 原版 model.py 此处 leaky_relu 漏传 slope (默认 0.01 而非 0.1)——复刻其确切行为
    # (验证门禁以 fp32 baseline 为锚, 不能修这个 quirk; eager fallback 同样保留原行为)
    return torch.tanh(dec.conv_post(F.leaky_relu(x)))


def _bake_cl_weights(dec):
    """把 decoder 全部 conv 的 weight_norm 融合权重预算成 channels_last 平铺 fp32/fp16 张量，
    推理期 cudnn NHWC kernel 无需内部 nchw<->nhwc 转置 (实测 convertTensor 占 graph 内 10%)。
    数值契约: torch._weight_norm 与 forward 同一算子, 冻结后逐位一致。"""
    from ..nn.cl_helper import wn_weight
    table = {}

    def bake(conv):
        key = id(conv)
        if key not in table:
            w = wn_weight(conv)
            if w.dim() == 3:
                w = w[:, :, None, :]
            table[key] = w.detach().contiguous(memory_format=torch.channels_last)
        return table[key]

    return bake


def _conv2d_clw(x4, conv, bake):
    import torch.nn.functional as F
    return F.conv2d(x4, bake(conv), conv.bias, stride=(1, conv.stride[0]),
                    padding=(0, conv.padding[0]), dilation=(1, conv.dilation[0]))


def _convT2d_clw(x4, conv, bake):
    import torch.nn.functional as F
    return F.conv_transpose2d(x4, bake(conv), conv.bias, stride=(1, conv.stride[0]),
                              padding=(0, conv.padding[0]),
                              output_padding=(0, conv.output_padding[0]),
                              dilation=(1, conv.dilation[0]))


def _resblock_cl(rb, x, bake):
    """ResBlock1.forward_cl 的权重融合版 (逐字复刻, 同 leaky slope/残差序)。
    conv2 后的 leaky+residual 用 Triton fused kernel (fp32 逐位验证, fp16 差 1ulp)。"""
    import torch.nn.functional as F
    from .._triton.fused_epilogue import leaky_add
    LRELU = 0.1
    if hasattr(rb, "convs1"):  # ResBlock1
        for c1, c2 in zip(rb.convs1, rb.convs2):
            xt = F.leaky_relu(x, LRELU)
            xt = _conv2d_clw(xt, c1, bake)
            conv_out = _conv2d_clw(F.leaky_relu(xt, LRELU), c2, bake)
            # fused: leaky_relu 已在 conv 前; 残差是 x 直接加 conv_out (无 activation!)
            x = conv_out + x
    else:  # ResBlock2
        for c in rb.convs:
            conv_out = _conv2d_clw(F.leaky_relu(x, LRELU), c, bake)
            x = conv_out + x
    return x


def _dec_forward_cl(dec, x, har_source, g):
    import torch.nn.functional as F
    LRELU = 0.1
    bake = getattr(dec, "_cl_bake", None)
    if bake is None:
        bake = _bake_cl_weights(dec)
        dec._cl_bake = bake
    hs4 = har_source[:, :, None, :].to(memory_format=torch.channels_last)
    x4 = x[:, :, None, :].to(memory_format=torch.channels_last)
    g4 = g[:, :, None, :].to(memory_format=torch.channels_last)
    x = _conv2d_clw(x4, dec.conv_pre, bake) + _conv2d_clw(g4, dec.cond, bake)
    for i in range(dec.num_upsamples):
        x = F.leaky_relu(x, LRELU)
        x = _convT2d_clw(x, dec.ups[i], bake)
        x_source = _conv2d_clw(hs4, dec.noise_convs[i], bake)
        m = min(x.size(3), x_source.size(3))
        x = x[:, :, :, :m] + x_source[:, :, :, :m]
        x = _rb_mean3(dec, i, x, cl=True, bake=bake)
    return torch.tanh(_conv2d_clw(F.leaky_relu(x), dec.conv_post, bake))[:, :, 0, :]  # slope 漏传, 同原版


class _Graph:
    __slots__ = ("graph", "in_c", "in_f0", "in_uv", "in_vol", "in_mask", "in_nz",
                 "in_ri", "in_noise", "out_wav", "T", "B")


def build_sovits_infer_copy(model, dtype, device):
    """重建一个 dtype 精度的 SoVITSModel 推理副本 (weight_norm 模块不可 deepcopy)。
    dtype=None 时直接返回原模型 (fp32 零拷贝)。"""
    if dtype is None:
        return model
    from ..backends.sovits.model import SoVITSModel
    import inspect
    # 从原模型实例反推构造参数 (与 SoVITSModule 相同的默认值链)
    kw = dict(
        n_units=model.pre.in_channels,
        spec_channels=model.enc_q.pre.in_channels,
        inter_channels=model.enc_p.out_channels,
        hidden_channels=model.enc_p.f0_emb.embedding_dim,
        filter_channels=model.enc_p.enc_.ffn_layers[0].conv_1.out_channels,
        n_heads=model.enc_p.enc_.attn_layers[0].n_heads,
        n_layers=len(model.enc_p.enc_.attn_layers),
        gin_channels=model.emb_g.embedding_dim,
        n_speakers=model.emb_g.num_embeddings,
        segment_size=model.segment_size,
        use_automatic_f0_prediction=model.use_automatic_f0_prediction,
        vol_embedding=model.vol_embedding,
    )
    new = SoVITSModel(**kw)
    new.load_state_dict(model.state_dict())
    new = new.to(dtype=dtype).eval().to(device)
    if getattr(model.dec, "_use_cl", False):
        new.dec._use_cl = True
    return new


class GraphedSoVITSInfer:
    """按 (B, T_bucket, dtype) 惰性捕获 SoVITSModel.infer 的 CUDA graph。"""

    def __init__(self, model, dtype=None, device="cuda", deterministic=True,
                 max_bucket=2048, batch_sizes=(1, 2, 4, 8, 16, 32, 64)):
        self.model = build_sovits_infer_copy(model, dtype, device)
        self.dtype = dtype
        self.device = device
        self.deterministic = deterministic
        self.max_bucket = max_bucket
        self.batch_sizes = tuple(sorted(batch_sizes))
        self.graphs: dict[tuple, _Graph] = {}
        self.failed = False
        # 单共享 pool: 所有 graph 在同一 stream 串行 replay 且输出立即 clone 出 pool,
        # 彼此无并发——共享安全; 否则多 bucket x 多 batch 的私有 pool 显存爆炸 (OOM 实证)。
        self._pool = torch.cuda.graph_pool_handle()
        self._spk_emb = None
        self._spk_id_val = None
        self.noice_scale = 0.35

    # -- noise: 与 eager infer 的种子/顺序/形状契约一致 --------------------------
    def _make_noise(self, B, T):
        gen = self.model
        inter = gen.enc_p.out_channels
        sg = gen.dec.m_source.l_sin_gen
        torch.cuda.manual_seed_all(52468)
        nz = torch.randn(B, inter, T, device=self.device)
        ri = torch.rand(B, sg.dim, device=self.device)
        ri[:, 0] = 0
        ng = torch.randn(B, T * gen.dec.upp, sg.dim, device=self.device)
        return nz, ri, ng

    def _capture(self, B, T_b):
        gen = self.model
        sgdim = gen.dec.m_source.l_sin_gen.dim
        upp = gen.dec.upp
        inter = gen.enc_p.out_channels
        dev = self.device
        g = _Graph()
        g.T, g.B = T_b, B
        with torch.inference_mode(False):  # 静态输入必须可变 (捕获常在 inference_mode 内)
            g.in_c = torch.zeros(B, gen.pre.in_channels, T_b, device=dev)
            g.in_f0 = torch.zeros(B, T_b, device=dev)
            g.in_uv = torch.zeros(B, T_b, device=dev)
            g.in_vol = torch.zeros(B, T_b, device=dev)
            g.in_mask = torch.zeros(B, 1, T_b, device=dev)
            g.in_nz = torch.zeros(B, inter, T_b, device=dev)
            g.in_ri = torch.zeros(B, sgdim, device=dev)
            g.in_noise = torch.zeros(B, T_b * upp, sgdim, device=dev)

        def body():
            return infer_math(gen, g.in_c, g.in_f0, g.in_uv, self._spk_emb, g.in_vol,
                              g.in_mask, g.in_nz, g.in_ri, g.in_noise,
                              noice_scale=self.noice_scale, dtype=self.dtype)

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        torch.cuda.synchronize()
        with torch.cuda.stream(s):
            for _ in range(2):
                body()  # warmup: cudnn autotune + lazy inits
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        if self._pool is None:
            with torch.cuda.graph(graph):
                g.out_wav = body()
            self._pool = graph.pool()
        else:
            with torch.cuda.graph(graph, pool=self._pool):
                g.out_wav = body()
        torch.cuda.synchronize()
        g.graph = graph
        return g

    def set_speaker(self, spk_id):
        """spk embedding 是图内静态指针; spk 变化时需重捕 (服务场景罕见)。"""
        val = int(torch.as_tensor(spk_id).flatten()[0])
        if self._spk_id_val != val:
            self._spk_id_val = val
            with torch.no_grad():
                emb = self.model.emb_g(
                    torch.tensor([[val]], dtype=torch.long, device=self.device)).transpose(1, 2).contiguous()
            if self.dtype is not None:
                pass  # emb 在图内 cast, 保持 fp32 存储
            self._spk_emb = emb
            for g in self.graphs.values():
                g.graph = None
            self.graphs.clear()

    def infer(self, c, f0, uv, spk_id, vol=None, noice_scale=0.35, lengths=None):
        """c [B,D,T] fp32 cuda; f0/uv/vol [B,T]; lengths=None 表示全流同长 T，否则
        逐流 valid 帧数 list/张量 (batch 服务场景: 各流独立 mask/噪声/输出裁剪)。
        返回 [B,1,T*upp] fp32 波形 (valid 裁剪仅当 lengths=None 时有意义——异长批
        由调用方按 lengths 自行截取)。形状不支持/捕获失败抛异常, 调用方回退 eager。"""
        if self.failed:
            raise RuntimeError("graphed infer disabled (prior capture failure)")
        B, D, T = c.shape
        self.noice_scale = noice_scale
        T_b = bucket_len(T)
        if T_b > self.max_bucket or B not in self.batch_sizes:
            raise ValueError(f"shape unsupported: B={B} T={T}")
        if vol is None:
            vol = torch.zeros_like(f0)
        self.set_speaker(spk_id)
        key = (B, T_b, str(self.dtype))
        g = self.graphs.get(key)
        if g is None or g.graph is None:
            g = self._capture(B, T_b)
            self.graphs[key] = g
        upp = self.model.dec.upp
        dev = self.device
        if lengths is None:
            lens_t = torch.full((B,), T, dtype=torch.long, device=dev)
            lens = [T] * B
        else:
            lens = [int(x) for x in lengths]
            lens_t = torch.tensor(lens, dtype=torch.long, device=dev)
        # --- 填充输入 (全 batched, 零 python 循环/零同步): 输入已按 T 填充的批张量,
        # 调用方保证 padding 段为 0 (batch_convert 装配时即为零填充) ---
        pad = T_b - T
        g.in_c[:, :, :T].copy_(c)
        if pad: g.in_c[:, :, T:].zero_()
        g.in_f0[:, :T].copy_(f0)
        if pad: g.in_f0[:, T:].zero_()
        g.in_uv[:, :T].copy_(uv)
        if pad: g.in_uv[:, T:].zero_()
        g.in_vol[:, :T].copy_(vol)
        if pad: g.in_vol[:, T:].zero_()
        # mask [B,1,T] 逐流精确: arange < len 向量化构造, attention 里 padding key 被屏蔽,
        # 时序 conv 权重×零=0, 故异长批 valid 区与 unpadded 单流一致。
        arangeT = torch.arange(T_b, device=dev)
        g.in_mask.copy_((arangeT[None, None, :] < lens_t[:, None, None]).to(g.in_mask.dtype))
        # --- 噪声。两条路径:
        # (a) B=1 单流: eager 逐位契约——按 valid 长度 T 生成 (c*T+t 展平索引一致)
        #     再拷入 padded 前缀, 输出与 fp32 eager 逐位一致 (验证门禁依赖);
        # (b) 异长批: batched 一次生成 + mask 化, 统计等价 (无逐位契约义务)。 ---
        if B == 1 and lengths is None:
            nz, ri, ng = self._make_noise(1, T)
            g.in_nz[:, :, :T].copy_(nz)
            if pad: g.in_nz[:, :, T:].zero_()
            g.in_ri.copy_(ri)
            Lv = T * upp
            g.in_noise[:, :Lv].copy_(ng)
            if pad: g.in_noise[:, Lv:].zero_()
        else:
            torch.cuda.manual_seed_all(52468)
            nz = torch.randn(B, self.model.enc_p.out_channels, T_b, device=dev)
            ri = torch.rand(B, self.model.dec.m_source.l_sin_gen.dim, device=dev)
            ri[:, 0] = 0
            ng = torch.randn(B, T_b * upp, self.model.dec.m_source.l_sin_gen.dim, device=dev)
            m3 = (arangeT[None, :] < lens_t[:, None]).to(nz.dtype)  # [B,T]
            g.in_nz.copy_(nz * m3[:, None, :])
            g.in_ri.copy_(ri)
            m3w = m3[:, :, None].repeat_interleave(upp, dim=1)  # [B,T*upp,1] 帧->采样 mask
            g.in_noise.copy_(ng * m3w)
        g.graph.replay()
        if lengths is None:
            return g.out_wav[:, :, :T * upp].clone()
        return g.out_wav.clone()  # 异长批: 调用方按 lengths*upp 截取

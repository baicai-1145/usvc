"""rift_dit backend: DiT + Rectified Flow (extracted from RIFT-SVC).

Source (read-only): RIFT-SVC/rift_svc/{dit.py,modules.py,rf.py}. Adapted:
jaxtyping removed; torchdiffeq.odeint -> fixed-grid Euler loop (identical
numerics: 'euler' on a uniform grid is exactly x_{i+1}=x_i+(t_{i+1}-t_i)f(t_i,x_i));
loss via usvc.train.objective.FlowMatchingObjective; mel norm via
MelNormalizer (-12/2); x_transformers kept (RotaryEmbedding).
"""
from __future__ import annotations

import math
import threading

import torch
import torch.nn.functional as F
from einops import rearrange, repeat
from torch import nn
from x_transformers.x_transformers import RotaryEmbedding, apply_rotary_pos_emb

try:
    from ..._triton.fused_adaln import ln_modulated, ln_plain
except Exception:  # no triton env — eager fallback inside ln_modulated handles non-cuda too
    def ln_modulated(x, scale, shift, eps, out_dtype):
        y = torch.nn.functional.layer_norm(x, x.shape[-1:], None, None, eps)
        return (y * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)).to(out_dtype)

    def ln_plain(x, eps, out_dtype):
        return torch.nn.functional.layer_norm(x, x.shape[-1:], None, None, eps).to(out_dtype)


def _ln_bf16(x, dim, eps):
    """gpu-v4 R1: unweighted LayerNorm that emits bf16 under autocast.
    torch keeps elementwise_affine=False LayerNorm in fp32, which — combined with the
    fp32 residual stream — forced every LN output to be saved in fp32 for backward and
    recast at the next GEMM (775 aten::copy_/step, 61ms, ~28% of the rift_dit step).
    Every consumer of these LN outputs is a bf16 GEMM or an fp32 elementwise chain,
    so emitting bf16 only removes pure-cast kernels; normalization itself stays fp32
    internally (same kernel)."""
    out = F.layer_norm(x, dim, None, None, eps)
    if torch.is_autocast_enabled() and x.is_cuda:
        return out.to(torch.get_autocast_dtype("cuda"))
    return out

from ...nn.normalization import MelNormalizer
from ...train.objective import FlowMatchingObjective
from ..._triton import _HAS_TRITON
from ..._triton import fused_attention as _fused_attention

__all__ = ["RIFTDiTModel", "DiT", "CondEmbedding", "InputEmbedding", "TimestepEmbedding"]


def exists(v):
    return v is not None


def lens_to_mask(t, length=None):  # [b] lengths -> [b,n] bool mask (True = valid)
    if not exists(length):
        length = t.amax()
    return torch.arange(length, device=t.device) < t[..., None]


class LoRALinear(nn.Module):
    def __init__(self, linear, rank, alpha):
        super().__init__()
        self.linear = linear
        self.rank = rank
        self.alpha = alpha
        self.scale = alpha / math.sqrt(rank)
        self.A = nn.Parameter(torch.zeros(linear.in_features, rank))
        self.B = nn.Parameter(torch.zeros(linear.out_features, rank))
        nn.init.normal_(self.A, mean=0, std=math.sqrt(rank) / linear.in_features)
        nn.init.zeros_(self.B)
        linear.weight.requires_grad = False
        if linear.bias is not None:
            linear.bias.requires_grad = False

    def forward(self, x):
        lora = (x @ self.A) @ self.B.T
        return self.linear(x) + lora * self.scale


class AdaLayerNormZero(nn.Module):  # returns modulated x + mlp-modulation params
    def __init__(self, dim):
        super().__init__()
        self.silu = nn.SiLU()
        self.proj = nn.Linear(dim, dim * 6)
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)

    def forward(self, x, emb=None):
        emb = self.proj(self.silu(emb))
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = torch.chunk(emb, 6, dim=1)
        if torch.is_autocast_enabled() and x.is_cuda:
            x = ln_modulated(x, scale_msa, shift_msa, self.norm.eps,
                             torch.get_autocast_dtype("cuda"))
        else:
            x = self.norm(x) * (1 + scale_msa[:, None]) + shift_msa[:, None]
        return x, gate_msa, shift_mlp, scale_mlp, gate_mlp


class AdaLayerNormZero_Final(nn.Module):  # final layer only (no mlp modulation)
    def __init__(self, dim):
        super().__init__()
        self.silu = nn.SiLU()
        self.proj = nn.Linear(dim, dim * 2)
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)

    def forward(self, x, emb):
        emb = self.proj(self.silu(emb))
        scale, shift = torch.chunk(emb, 2, dim=1)
        return _ln_bf16(x, self.norm.normalized_shape, self.norm.eps) * (1 + scale)[:, None, :] + shift[:, None, :]


class ReLU2(nn.Module):
    def forward(self, x):
        # gpu-v4 R11: square() under autocast dispatches pow(2) which is fp32-promoted
        # — this silently turned the whole ConvMLP tail (activation, dropout, backward
        # grad chain) into fp32 and back-cast at mlp_out. r*r keeps bf16 end to end.
        # Math is bit-identical: a*a and pow(a,2) share the same single rounding.
        r = F.relu(x, inplace=True)
        return r * r


class ConvMLP(nn.Module):
    def __init__(self, dim, dim_out=None, mult=4, dropout=0.0, kernel_size=7):
        super().__init__()
        inner_dim = int(dim * mult)
        dim_out = dim_out if dim_out is not None else dim
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim)
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.activation = ReLU2()
        self.dropout = nn.Dropout(dropout)
        self.mlp_proj = nn.Linear(dim, inner_dim)
        self.mlp_out = nn.Linear(inner_dim, dim_out)

    def forward(self, x):  # B,T,C -> B,C,T dwconv -> B,T,C
        if torch.is_autocast_enabled() and x.is_cuda:
            # gpu-v4 R3b: channels-last conv2d depthwise — cudnn NHWC depthwise kernels
            # are ~2.2x faster fwd+bwd than the native NCHW path at k31 shapes, and the
            # transposes to/from channels-last are the only extra traffic.
            xc = x.transpose(1, 2).contiguous().unsqueeze(2).contiguous(memory_format=torch.channels_last)
            w4 = self.dwconv.weight.unsqueeze(2).contiguous(memory_format=torch.channels_last)
            xc = F.conv2d(xc, w4, self.dwconv.bias, padding=(0, self.dwconv.padding[0]),
                          dilation=(1, self.dwconv.dilation[0]), groups=self.dwconv.groups)
            nx = _ln_bf16(xc.squeeze(2).transpose(1, 2), self.norm.normalized_shape, self.norm.eps)
        else:
            nx = self.norm(self.dwconv(x.transpose(1, 2)).transpose(1, 2))
        return self.mlp_out(self.dropout(self.activation(self.mlp_proj(nx))))


class _TritonAttentionFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, scale, mask):
        ctx.save_for_backward(q, k, v, mask)
        ctx.scale = scale
        return _fused_attention.attention(q, k, v, scale, attn_mask=mask if mask.numel() else None)

    @staticmethod
    def backward(ctx, grad_out):
        q, k, v, mask = ctx.saved_tensors
        with torch.enable_grad():
            q_ = q.detach().requires_grad_(True)
            k_ = k.detach().requires_grad_(True)
            v_ = v.detach().to(q.dtype).requires_grad_(True)
            attn_mask = None if mask.numel() == 0 else mask[:, None, None, :]
            out = F.scaled_dot_product_attention(
                q_, k_, v_, attn_mask=attn_mask, dropout_p=0.0,
                is_causal=False, scale=ctx.scale)
            grads = torch.autograd.grad(out, (q_, k_, v_), grad_out)
        return grads[0], grads[1], grads[2].to(v.dtype), None, None


class Attention(nn.Module):
    def __init__(self, dim, head_dim=64, dropout=0.0, triton_attention=False):
        if not hasattr(F, "scaled_dot_product_attention"):
            raise ImportError("Attention requires PyTorch 2.0, to use it, please upgrade PyTorch to 2.0.")
        super().__init__()
        self.dim = dim
        assert dim % head_dim == 0
        self.head_dim = head_dim
        self.num_heads = int(dim // head_dim)
        self.inner_dim = dim
        self.dropout = dropout
        self.triton_attention = bool(triton_attention)
        self._triton_attention_failed = False
        self.scale = 1 / dim
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self._qkv_fused = False
        self._rope_fast = None
        self.norm_q = nn.LayerNorm(head_dim, elementwise_affine=False, eps=1e-6)
        self.norm_k = nn.LayerNorm(head_dim, elementwise_affine=False, eps=1e-6)
        self.attn_out = nn.Linear(dim, dim)
        self.attn_dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None, rope=None):  # x [b n d]
        if getattr(self, '_qkv_fused', False):
            # gpu-v3 R9: single merged GEMM, then head-wise slice. Bitwise identical per row
            # because cuBLAS rows are independent; the rope path uses the fused kernel.
            qkv = torch.nn.functional.linear(x, self._qkv_w, self._qkv_b)
            query, key, value = qkv.split(self.dim, dim=-1)
        else:
            query = self.q_proj(x)
            key = self.k_proj(x)
            value = self.v_proj(x)
        if rope is not None:
            freqs, xpos_scale = rope
            q_xpos_scale, k_xpos_scale = (xpos_scale, xpos_scale ** -1.) if xpos_scale is not None else (1., 1.)
            rope_fast = getattr(self, '_rope_fast', None)
            if rope_fast is not None and q_xpos_scale == 1. and x.is_cuda:
                # gpu-v3 R9: fused Triton rope (verified bitwise fwd / noise-level bwd).
                # k uses scale**-1 — for the xpos-disabled path scale is exactly 1.0 so
                # the same tables apply; a non-1.0 scale falls back to the eager chain.
                from ..._triton.fused_rope import apply_rope_fused
                cos_t, sin_t = rope_fast
                query = apply_rope_fused(query, cos_t, sin_t, self.head_dim)
                key = apply_rope_fused(key, cos_t, sin_t, self.head_dim)
            else:
                query = apply_rotary_pos_emb(query, freqs, q_xpos_scale)
                key = apply_rotary_pos_emb(key, freqs, k_xpos_scale)
        query, key, value = (i.view(x.shape[0], -1, self.num_heads, self.head_dim).transpose(1, 2) for i in (query, key, value))
        if torch.is_autocast_enabled() and query.is_cuda and query.stride(-1) == 1:
            # gpu-v4 R2: fused LN reads the transposed head layout directly (no clone)
            # and emits bf16 — eager emits fp32 through a contiguous copy.
            query = ln_plain(query, self.norm_q.eps, torch.get_autocast_dtype("cuda"))
            key = ln_plain(key, self.norm_k.eps, torch.get_autocast_dtype("cuda"))
        else:
            query = self.norm_q(query)
            key = self.norm_k(key)
        attn_mask = None
        if self.triton_attention and not self._triton_attention_failed and _HAS_TRITON and x.is_cuda:
            mask_for_kernel = mask if mask is not None else x.new_empty((0,), dtype=torch.bool)
            try:
                x = _TritonAttentionFunction.apply(query, key, value, self.scale, mask_for_kernel)
            except Exception as exc:
                self._triton_attention_failed = True
                print(f"[triton_attention] disabled after runtime failure: {type(exc).__name__}: {str(exc)[:160]}")
                if mask is not None:
                    attn_mask = rearrange(mask, 'b n -> b 1 1 n').expand(x.shape[0], self.num_heads, query.shape[-2], key.shape[-2])
                x = F.scaled_dot_product_attention(query, key, value, attn_mask=attn_mask, dropout_p=0.0, is_causal=False, scale=self.scale)
        else:
            if mask is not None:
                attn_mask = rearrange(mask, 'b n -> b 1 1 n').expand(x.shape[0], self.num_heads, query.shape[-2], key.shape[-2])
            x = F.scaled_dot_product_attention(query, key, value, attn_mask=attn_mask, dropout_p=0.0, is_causal=False, scale=self.scale)
        x = x.transpose(1, 2).reshape(x.shape[0], -1, self.num_heads * self.head_dim).to(query.dtype)
        x = self.attn_dropout(self.attn_out(x))
        if mask is not None:
            x = x.masked_fill(~rearrange(mask, 'b n -> b n 1'), 0.)
        return x


class DiTBlock(nn.Module):
    def __init__(self, dim, head_dim, ff_mult=4, dropout=0.0, kernel_size=31, triton_attention=False):
        super().__init__()
        self.attn_norm = AdaLayerNormZero(dim)
        self.attn = Attention(dim, head_dim=head_dim, dropout=dropout, triton_attention=triton_attention)
        self.mlp_norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = ConvMLP(dim=dim, mult=ff_mult, dropout=dropout, kernel_size=kernel_size)

    def forward(self, x, t, mask=None, rope=None):
        norm, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.attn_norm(x, emb=t)
        x = x + gate_msa.unsqueeze(1) * self.attn(norm, mask=mask, rope=rope)
        # gpu-v4 R2: fused LN+modulate kernel (fp32 stats, bf16 output direct,
        # no fp32 intermediates hitting DRAM). scale/shift are bf16 slices of the
        # AdaLN projection — contiguity enforced inside the kernel wrapper.
        if torch.is_autocast_enabled() and x.is_cuda:
            norm = ln_modulated(x, scale_mlp, shift_mlp, self.mlp_norm.eps,
                                torch.get_autocast_dtype("cuda"))
        else:
            norm = self.mlp_norm(x) * (1 + scale_mlp[:, None]) + shift_mlp[:, None]
        return x + gate_mlp.unsqueeze(1) * self.mlp(norm)


class SinusPositionEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x, scale=1000):
        half_dim = self.dim // 2
        emb = torch.exp(torch.arange(half_dim, device=x.device).float() * (-math.log(10000) / (half_dim - 1)))
        emb = scale * x.unsqueeze(1) * emb.unsqueeze(0)
        return torch.cat((emb.sin(), emb.cos()), dim=-1)


class TimestepEmbedding(nn.Module):
    def __init__(self, dim, freq_embed_dim=256):
        super().__init__()
        self.time2emb = SinusPositionEmbedding(freq_embed_dim)
        self.time_emb = nn.Linear(freq_embed_dim, dim)
        self.act = nn.SiLU()
        self.proj = nn.Linear(dim, dim)

    def forward(self, timestep):
        time = self.time2emb(timestep)
        time = self.time_emb(time.to(self.time_emb.weight.dtype))
        return self.proj(self.act(time))


class CondEmbedding(nn.Module):
    def __init__(self, cvec_dim, cond_dim):
        super().__init__()
        self.cvec_dim = cvec_dim
        self.cond_dim = cond_dim
        self.f0_embed = nn.Linear(1, cond_dim)
        self.rms_embed = nn.Linear(1, cond_dim)
        self.cvec_embed = nn.Linear(cvec_dim, cond_dim)
        self.out = nn.Linear(cond_dim, cond_dim)
        self.ln_cvec = nn.LayerNorm(cond_dim, elementwise_affine=False, eps=1e-6)
        self.ln = nn.LayerNorm(cond_dim, elementwise_affine=True, eps=1e-6)

    def forward(self, f0, rms, cvec):  # [b n] -> [b n 1]
        if f0.ndim == 2:
            f0 = f0.unsqueeze(-1)
        if rms.ndim == 2:
            rms = rms.unsqueeze(-1)
        cond = self.f0_embed(f0 / 1200) + self.rms_embed(rms) + self.ln_cvec(self.cvec_embed(cvec))
        return self.ln(self.out(cond))


class InputEmbedding(nn.Module):
    def __init__(self, mel_dim, out_dim):
        super().__init__()
        self.mel_embed = nn.Linear(mel_dim, out_dim)
        self.proj = nn.Linear(2 * out_dim, out_dim)
        self.ln = nn.LayerNorm(out_dim, elementwise_affine=False, eps=1e-6)

    def forward(self, x, cond_embed):
        return self.ln(self.proj(torch.cat((self.mel_embed(x), cond_embed), dim=-1)))


class DiT(nn.Module):
    def __init__(self, dim, depth, head_dim=64, dropout=0.0, ff_mult=4, n_mel_channels=128,
                 num_speaker=1, cvec_dim=768, kernel_size=31, triton_attention=False, zero_null_spk=False, init_std=1):
        super().__init__()
        self.num_speaker = num_speaker
        self.spk_embed = nn.Embedding(num_speaker, dim)
        self.null_spk_embed = nn.Embedding(1, dim)
        self.tembed = TimestepEmbedding(dim)
        self.cond_embed = CondEmbedding(cvec_dim, dim)
        self.input_embed = InputEmbedding(n_mel_channels, dim)
        self.rotary_embed = RotaryEmbedding(head_dim)
        self.dim = dim
        self.depth = depth
        self.transformer_blocks = nn.ModuleList(DiTBlock(dim, head_dim, ff_mult, dropout, kernel_size, triton_attention) for _ in range(depth))
        self.norm_out = AdaLayerNormZero_Final(dim)
        self.output = nn.Linear(dim, n_mel_channels)
        self.init_std = init_std
        self.apply(self._init_weights)
        for block in self.transformer_blocks:
            nn.init.constant_(block.attn_norm.proj.weight, 0)
            nn.init.constant_(block.attn_norm.proj.bias, 0)
        for p in (self.norm_out.proj, self.output):
            nn.init.constant_(p.weight, 0)
            nn.init.constant_(p.bias, 0)
        if zero_null_spk:
            self.null_spk_embed.weight.data.zero_()
            self.null_spk_embed.requires_grad = False

    def _init_weights(self, module):  # spectral parameterization (arXiv:2310.17813)
        if isinstance(module, nn.Linear):
            fan_out, fan_in = module.weight.shape
            init_std = (self.init_std / math.sqrt(fan_in)) * min(1, math.sqrt(fan_out / fan_in))
            nn.init.normal_(module.weight, mean=0.0, std=init_std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Conv1d):
            fan_out = module.weight.shape[0]
            fan_in = module.weight.shape[1] * module.weight.shape[2]
            init_std = (self.init_std / math.sqrt(fan_in)) * min(1, math.sqrt(fan_out / fan_in))
            nn.init.normal_(module.weight, mean=0.0, std=init_std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.init_std / math.sqrt(self.dim))

    def forward(self, x, spk, f0, rms, cvec, time, drop_speaker=False, mask=None, skip_layers=None):
        batch, seq_len = x.shape[0], x.shape[1]
        if time.ndim == 0:
            time = repeat(time, ' -> b', b=batch)
        if isinstance(drop_speaker, bool):
            # Phase-4-R13: `torch.full(..., fill_value=<python bool>)` performs a
            # pageable host->device copy, which shows up as 8.3% of the whole step
            # (Memcpy HtoD 436ms / 196 calls in the profile) and is illegal in spirit
            # inside a captured graph. Cache one constant-filled buffer per
            # (value, batch) and reuse it, so replay does zero H2D.
            key = (bool(drop_speaker), int(batch), str(x.device))
            cache = getattr(self, "_ds_buf_cache", None)
            if cache is None:
                cache = self._ds_buf_cache = {}
            buf = cache.get(key)
            if buf is None:
                buf = torch.full((batch,), bool(drop_speaker), dtype=torch.bool, device=x.device)
                cache[key] = buf
            drop_speaker = buf
        spk_embeds = self.spk_embed(spk)
        null_spk_embeds = self.null_spk_embed(torch.zeros_like(spk, dtype=torch.long))
        spk_embeds = torch.where(drop_speaker.unsqueeze(-1), null_spk_embeds, spk_embeds)
        t = self.tembed(time) + spk_embeds
        x = self.input_embed(x, self.cond_embed(f0, rms, cvec))
        # gpu-v4 R1: the input embed ends in an unweighted LayerNorm which autocast
        # keeps in fp32 — that dragged the whole block stream into fp32 (every LN
        # output got stored fp32 + recast bf16 at each GEMM: 775 copy_/step, 61ms).
        # The LN output only ever feeds bf16 GEMMs inside the blocks, so the stream
        # can carry bf16 without touching a single rounding in the math chain.
        if torch.is_autocast_enabled():
            x = x.to(torch.get_autocast_dtype("cuda"))
        # Phase-4-R6: precompute the RoPE table OUTSIDE the captured graph.
        # x_transformers' RotaryEmbedding derives `max_pos = t.max() + 1` from a
        # device tensor, which is a device->host sync (illegal during graph capture).
        # Cache per seq_len; the table is a pure function of seq_len.
        rope = self._cached_rope(seq_len, x.device)
        # gpu-v3 R9: attach fused rope tables + merged QKV views to every attention block.
        # Both are graph-safe (buffers live across replays) and numerics are gated:
        # rope fwd bitwise, qkv-GEMM merge row-independent bitwise.
        self._setup_fast_path(seq_len, x.device)
        if isinstance(skip_layers, int):
            skip_layers = [skip_layers]
        for i, block in enumerate(self.transformer_blocks):
            if skip_layers is not None and i in skip_layers:
                continue
            x = block(x, t, mask=mask, rope=rope)
        return self.output(self.norm_out(x, t))

    def _setup_fast_path(self, seq_len, device):
        key = (int(seq_len), str(device))
        cache = getattr(self, "_rope_tab_cache", None)
        if cache is None:
            cache = self._rope_tab_cache = {}
        tabs = cache.get(key)
        for block in self.transformer_blocks:
            attn = block.attn
            if not getattr(attn, "_qkv_fused", False):
                attn._qkv_w = torch.cat([attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight], dim=0)
                qb, kb, vb = attn.q_proj.bias, attn.k_proj.bias, attn.v_proj.bias
                attn._qkv_b = torch.cat([qb, kb, vb], dim=0) if qb is not None else None
                attn._qkv_fused = True
            if tabs is None:
                from ..._triton.fused_rope import rope_tables
                freqs, xpos_scale = self._cached_rope(seq_len, device)
                # fused path only when k scale == q scale (xpos disabled -> scale is exactly 1.0);
                # a tensor scale would need separate q/k tables — fall back to eager there.
                if not torch.is_tensor(xpos_scale):
                    tabs = rope_tables(freqs, xpos_scale)
                    cache[key] = tabs
            if attn._rope_fast is not tabs:
                attn._rope_fast = tabs

    def _cached_rope(self, seq_len, device):
        """Phase-4-R6: RoPE table precomputed outside the captured graph.

        x_transformers' RotaryEmbedding derives `max_pos = t.max() + 1` from a device
        tensor — a device->host sync that is illegal during CUDA-graph capture. The
        table is a pure function of seq_len, so cache it per (seq_len, device).
        """
        cache = getattr(self, "_rope_cache", None)
        if cache is None:
            cache = self._rope_cache = {}
        key = (int(seq_len), str(device))
        r = cache.get(key)
        if r is None:
            from x_transformers.x_transformers import arange
            r = self.rotary_embed.forward(arange(int(seq_len), device=device))
            cache[key] = r
        return r

    def apply_lora(self, rank, alpha):
        for n, p in self.named_parameters():
            p.requires_grad = False
        self.spk_embed.weight.requires_grad = True
        for block in self.transformer_blocks:  # LoRA on k_proj/v_proj only
            block.attn.k_proj = LoRALinear(block.attn.k_proj, rank, alpha)
            block.attn.v_proj = LoRALinear(block.attn.v_proj, rank, alpha)

    def merge_lora(self):
        for block in self.transformer_blocks:
            for name in ("k_proj", "v_proj"):
                proj = getattr(block.attn, name)
                if isinstance(proj, LoRALinear):
                    with torch.no_grad():
                        proj.linear.weight.add_(proj.B @ proj.A.T)
                    setattr(block.attn, name, proj.linear)

    def freeze_adaln_and_tembed(self):
        for p in list(self.tembed.parameters()) + list(self.norm_out.parameters()):
            p.requires_grad = False
        for block in self.transformer_blocks:
            for p in block.attn_norm.parameters():
                p.requires_grad = False


class RIFTDiTModel(nn.Module):
    """DiT + Rectified Flow (RIFT-SVC rf.py adaptation; torchdiffeq -> Euler)."""

    def __init__(self, dim=512, depth=8, head_dim=64, dropout=0.0, ff_mult=4,
                 n_mel_channels=128, num_speaker=1, cvec_dim=768, kernel_size=31,
                 zero_null_spk=False, init_std=1, time_schedule="lognorm", loss_type="l2", triton_attention=False):
        super().__init__()
        self.transformer = DiT(dim=dim, depth=depth, head_dim=head_dim, dropout=dropout,
                               ff_mult=ff_mult, n_mel_channels=n_mel_channels, num_speaker=num_speaker,
                               cvec_dim=cvec_dim, kernel_size=kernel_size, zero_null_spk=zero_null_spk,
                               triton_attention=triton_attention, init_std=init_std)
        self.normalizer = MelNormalizer(spec_min=-12, spec_max=2)
        self.objective = FlowMatchingObjective(self.normalizer, time_schedule=time_schedule, loss_type=loss_type)
        self.n_mel_channels = n_mel_channels
        self._graph_sampler = None
        self._graph_failed = False

    @property
    def device(self):
        return next(self.parameters()).device

    def compute_velocity(self, xt, t, cond):
        return self.transformer(x=xt, spk=cond["spk_id"], f0=cond["f0"], rms=cond["rms"],
                                cvec=cond["cvec"], time=t, drop_speaker=cond.get("drop_speaker", False),
                                mask=cond.get("mask", None))

    def forward(self, mel, spk_id, f0, rms, cvec, frame_len=None, drop_speaker=False):
        """Flow-matching training loss. Returns (loss, pred)."""
        batch, seq_len = mel.shape[0], mel.shape[1]
        if not exists(frame_len):
            frame_len = torch.full((batch,), seq_len, device=mel.device)
        mask = lens_to_mask(frame_len, length=seq_len)
        cond = {"spk_id": spk_id, "f0": f0, "rms": rms, "cvec": cvec,
                "drop_speaker": drop_speaker, "mask": mask}
        last_pred = {}

        def vfn(xt, t, c):
            last_pred["pred"] = self.compute_velocity(xt, t, c)
            return last_pred["pred"]

        loss = self.objective.compute_loss(mel, vfn, cond, mask=mask)
        return loss, last_pred["pred"]

    @torch.no_grad()
    def sample(self, src_mel, spk_id, f0, rms, cvec, frame_len=None, steps=32,
               bad_cvec=None, ds_cfg_strength=0.0, spk_cfg_strength=0.0,
               skip_cfg_strength=0.0, cfg_skip_layers=None, cfg_rescale=0.7,
               solver="euler", use_cuda_graph=False):
        """Sample with an optional fixed-shape CUDA graph and eager fallback."""
        graph_ok = (use_cuda_graph and solver == "euler" and not cfg_skip_layers
                    and src_mel.is_cuda and src_mel.shape[0] == 1 and not self._graph_failed)
        if graph_ok:
            try:
                if self._graph_sampler is None:
                    self._graph_sampler = RIFTDiTGraphSampler(self)
                return self._graph_sampler.sample(
                    src_mel, spk_id, f0, rms, cvec, frame_len, steps,
                    bad_cvec, ds_cfg_strength, spk_cfg_strength, cfg_rescale)
            except Exception:
                self._graph_failed = True
                self._graph_sampler = None
        return self._sample_eager(
            src_mel, spk_id, f0, rms, cvec, frame_len, steps, bad_cvec,
            ds_cfg_strength, spk_cfg_strength, skip_cfg_strength, cfg_skip_layers,
            cfg_rescale, solver)

    def _sample_eager(self, src_mel, spk_id, f0, rms, cvec, frame_len=None, steps=32,
                      bad_cvec=None, ds_cfg_strength=0.0, spk_cfg_strength=0.0,
                      skip_cfg_strength=0.0, cfg_skip_layers=None, cfg_rescale=0.7,
                      solver="euler"):
        """Eager ODE sampler. ``solver`` controls the fixed-grid integrator."""
        self.eval()
        batch, mel_seq_len, num_mel_channels = src_mel.shape
        device = src_mel.device
        if not exists(frame_len):
            frame_len = torch.full((batch,), mel_seq_len, device=device)
        mask = lens_to_mask(frame_len, length=mel_seq_len)

        def fn(t, x):
            use_ds_cfg = ds_cfg_strength > 1e-5
            use_spk_cfg = spk_cfg_strength > 1e-5
            use_skip_cfg = skip_cfg_strength > 1e-5
            cfg_flag = use_ds_cfg or use_skip_cfg or use_spk_cfg
            if use_ds_cfg:
                assert exists(bad_cvec), "bad_cvec is required when cfg_strength is greater than 0"
            num_cond = 1 + int(use_ds_cfg) + int(use_spk_cfg)
            std_pred = None
            if num_cond == 1:
                pred = self.transformer(x=x, spk=spk_id, f0=f0, rms=rms, cvec=cvec, time=t, mask=mask)
                if cfg_rescale > 1e-5 and cfg_flag:
                    std_pred = pred.std()
            else:
                orig_batch = x.shape[0]
                x_batched = x.repeat_interleave(num_cond, dim=0)
                spk_batched = spk_id.repeat_interleave(num_cond, dim=0)
                f0_batched = f0.repeat_interleave(num_cond, dim=0)
                rms_batched = rms.repeat_interleave(num_cond, dim=0)
                t_batched = t.repeat_interleave(num_cond, dim=0) if isinstance(t, torch.Tensor) and t.ndim > 0 else t
                mask_batched = mask.repeat_interleave(num_cond, dim=0) if exists(mask) else None
                # cvec per cond: [cvec, bad_cvec][ds] then [., cvec][spk]
                if use_ds_cfg and use_spk_cfg:
                    cvec_batched = torch.stack([cvec, bad_cvec, cvec], dim=1).reshape(-1, *cvec.shape[1:])
                elif use_ds_cfg:
                    cvec_batched = torch.stack([cvec, bad_cvec], dim=1).reshape(-1, *cvec.shape[1:])
                else:
                    cvec_batched = cvec.repeat_interleave(num_cond, dim=0)
                drop_speaker_batched = torch.zeros(orig_batch * num_cond, dtype=torch.bool, device=x.device)
                if use_spk_cfg:
                    drop_speaker_batched[num_cond - 1::num_cond] = True
                preds_batched = self.transformer(x=x_batched, spk=spk_batched, f0=f0_batched, rms=rms_batched,
                                                 cvec=cvec_batched, time=t_batched, mask=mask_batched,
                                                 drop_speaker=drop_speaker_batched)
                if cfg_rescale > 1e-5 and cfg_flag:
                    std_pred = preds_batched[0::num_cond].std()
                preds_reshaped = preds_batched.reshape(orig_batch, num_cond, *preds_batched.shape[1:])
                pred = preds_reshaped[:, 0]
                cond_idx = 1
                if use_ds_cfg:
                    pred = pred + (pred - preds_reshaped[:, cond_idx]) * ds_cfg_strength
                    cond_idx += 1
                if use_spk_cfg:
                    pred = pred + (pred - preds_reshaped[:, cond_idx]) * spk_cfg_strength
            if use_skip_cfg:
                skip_pred = self.transformer(x=x, spk=spk_id, f0=f0, rms=rms, cvec=cvec, time=t,
                                             mask=mask, skip_layers=cfg_skip_layers)
                pred = pred + (pred - skip_pred) * skip_cfg_strength
            if cfg_rescale > 1e-5 and cfg_flag:
                std_cfg = pred.std()
                pred = cfg_rescale * (pred * (std_pred / std_cfg.clamp_min(1e-6))) + (1 - cfg_rescale) * pred
            return pred

        y0 = torch.randn(batch, mel_seq_len, num_mel_channels, device=self.device, dtype=src_mel.dtype)
        y0 = y0.masked_fill(~mask.unsqueeze(-1), 0)
        t = torch.linspace(0, 1, steps, device=self.device, dtype=src_mel.dtype)
        # fixed-grid Euler == torchdiffeq odeint(method='euler') on same grid
        trajectory = [y0]
        x = y0
        for i in range(steps - 1):
            dt = t[i + 1] - t[i]
            if solver == "euler":
                x = x + dt * fn(t[i], x)
            elif solver == "midpoint":
                mid = x + 0.5 * dt * fn(t[i], x)
                x = x + dt * fn(t[i] + 0.5 * dt, mid)
            elif solver == "heun":
                pred = fn(t[i], x)
                x = x + 0.5 * dt * (pred + fn(t[i + 1], x + dt * pred))
            else:
                raise ValueError(f"unknown RIFT solver: {solver!r}")
            trajectory.append(x)
        trajectory = torch.stack(trajectory)
        out = self.normalizer.denorm(trajectory[-1])
        out = torch.where(mask.unsqueeze(-1), out, src_mel)
        return out, trajectory


class RIFTDiTGraphSampler:
    """Fixed-shape CUDA graph for the Euler sampling loop.

    Inputs and the initial noise are copied into persistent buffers before replay. A
    length change only updates the mask, so one graph remains reusable for a stream
    with stable frame count. Capture failures are intentionally handled by the model
    wrapper, which permanently returns to the eager sampler.
    """

    def __init__(self, model):
        self.model = model
        self.graph = None
        self.key = None
        self._lock = threading.Lock()

    def _capture(self, src_mel, spk_id, f0, rms, cvec, frame_len, steps,
                 bad_cvec, ds_cfg_strength, spk_cfg_strength, cfg_rescale):
        if src_mel.shape[0] != 1:
            raise ValueError("RIFT CUDA graph currently supports batch size 1")
        device = src_mel.device
        batch, seq_len, _ = src_mel.shape
        mask = lens_to_mask(frame_len, length=seq_len)
        use_ds = ds_cfg_strength > 1e-5
        use_spk = spk_cfg_strength > 1e-5
        num_cond = 1 + int(use_ds) + int(use_spk)
        if use_ds and bad_cvec is None:
            raise ValueError("bad_cvec is required when ds CFG is enabled")
        with torch.inference_mode(False):
            self.src = torch.empty_like(src_mel)
            self.spk = torch.empty_like(spk_id)
            self.f0 = torch.empty_like(f0)
            self.rms = torch.empty_like(rms)
            self.cvec = torch.empty_like(cvec)
            self.bad_cvec = torch.empty_like(bad_cvec) if use_ds else None
            self.mask = torch.empty_like(mask)
            self.noise = torch.empty_like(src_mel)
            self.times = torch.linspace(0, 1, steps, device=device, dtype=src_mel.dtype)
            self.trajectory = torch.empty((steps, *src_mel.shape), device=device,
                                           dtype=src_mel.dtype)
        self.src.copy_(src_mel)
        self.spk.copy_(spk_id)
        self.f0.copy_(f0)
        self.rms.copy_(rms)
        self.cvec.copy_(cvec)
        if use_ds:
            self.bad_cvec.copy_(bad_cvec)
        self.mask.copy_(mask)
        self.noise.copy_(src_mel)

        def velocity(x, t):
            if num_cond == 1:
                pred = self.model.transformer(x=x, spk=self.spk, f0=self.f0,
                                              rms=self.rms, cvec=self.cvec, time=t,
                                              mask=self.mask)
                return pred
            x_b = x.repeat_interleave(num_cond, dim=0)
            spk_b = self.spk.repeat_interleave(num_cond, dim=0)
            f0_b = self.f0.repeat_interleave(num_cond, dim=0)
            rms_b = self.rms.repeat_interleave(num_cond, dim=0)
            t_b = t.repeat_interleave(num_cond, dim=0) if t.ndim > 0 else t
            mask_b = self.mask.repeat_interleave(num_cond, dim=0)
            if use_ds and use_spk:
                cvec_b = torch.stack([self.cvec, self.bad_cvec, self.cvec], dim=1)
                cvec_b = cvec_b.reshape(-1, *self.cvec.shape[1:])
            elif use_ds:
                cvec_b = torch.stack([self.cvec, self.bad_cvec], dim=1)
                cvec_b = cvec_b.reshape(-1, *self.cvec.shape[1:])
            else:
                cvec_b = self.cvec.repeat_interleave(num_cond, dim=0)
            drop = (torch.arange(num_cond, device=device) == (num_cond - 1)) if use_spk else torch.zeros(
                (num_cond,), dtype=torch.bool, device=device)
            pred_b = self.model.transformer(x=x_b, spk=spk_b, f0=f0_b, rms=rms_b,
                                             cvec=cvec_b, time=t_b, mask=mask_b,
                                             drop_speaker=drop)
            pred_b = pred_b.reshape(batch, num_cond, *pred_b.shape[1:])
            pred = pred_b[:, 0]
            idx = 1
            std_pred = pred_b[:, 0].std() if cfg_rescale > 1e-5 else None
            if use_ds:
                pred = pred + (pred - pred_b[:, idx]) * ds_cfg_strength
                idx += 1
            if use_spk:
                pred = pred + (pred - pred_b[:, idx]) * spk_cfg_strength
            if cfg_rescale > 1e-5:
                std_cfg = pred.std()
                pred = cfg_rescale * (pred * (std_pred / std_cfg.clamp_min(1e-6))) + (1 - cfg_rescale) * pred
            return pred

        stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(stream):
            x = self.noise
            self.trajectory[0].copy_(x)
            for i in range(steps - 1):
                x = x + (self.times[i + 1] - self.times[i]) * velocity(x, self.times[i])
                x = torch.where(self.mask.unsqueeze(-1), x, torch.zeros_like(x))
                self.trajectory[i + 1].copy_(x)
        torch.cuda.current_stream(device).wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            x = self.noise
            self.trajectory[0].copy_(x)
            for i in range(steps - 1):
                x = x + (self.times[i + 1] - self.times[i]) * velocity(x, self.times[i])
                x = torch.where(self.mask.unsqueeze(-1), x, torch.zeros_like(x))
                self.trajectory[i + 1].copy_(x)
        self.key = (seq_len, steps, src_mel.dtype, float(ds_cfg_strength),
                    float(spk_cfg_strength), float(cfg_rescale), bool(use_ds), bool(use_spk))

    def sample(self, src_mel, spk_id, f0, rms, cvec, frame_len, steps,
               bad_cvec, ds_cfg_strength, spk_cfg_strength, cfg_rescale):
        # Persistent graph buffers are shared by one engine. Serialize replay so
        # concurrent requests cannot overwrite another request's conditions/noise.
        with self._lock:
            return self._sample_locked(src_mel, spk_id, f0, rms, cvec, frame_len, steps,
                                       bad_cvec, ds_cfg_strength, spk_cfg_strength, cfg_rescale)

    def _sample_locked(self, src_mel, spk_id, f0, rms, cvec, frame_len, steps,
                       bad_cvec, ds_cfg_strength, spk_cfg_strength, cfg_rescale):
        key = (src_mel.shape[1], steps, src_mel.dtype, float(ds_cfg_strength),
               float(spk_cfg_strength), float(cfg_rescale), bad_cvec is not None,
               spk_cfg_strength > 1e-5)
        if self.graph is None or self.key != key:
            self._capture(src_mel, spk_id, f0, rms, cvec, frame_len, steps, bad_cvec,
                          ds_cfg_strength, spk_cfg_strength, cfg_rescale)
        self.src.copy_(src_mel)
        self.spk.copy_(spk_id)
        self.f0.copy_(f0)
        self.rms.copy_(rms)
        self.cvec.copy_(cvec)
        if bad_cvec is not None:
            self.bad_cvec.copy_(bad_cvec)
        self.mask.copy_(lens_to_mask(frame_len, length=src_mel.shape[1]))
        noise = torch.randn_like(src_mel).masked_fill(~self.mask.unsqueeze(-1), 0)
        self.noise.copy_(noise)
        self.graph.replay()
        trajectory = self.trajectory.clone()
        out = self.model.normalizer.denorm(trajectory[-1])
        out = torch.where(self.mask.unsqueeze(-1), out, self.src)
        return out, trajectory

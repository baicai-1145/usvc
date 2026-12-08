"""Fast MLX convolution primitives: Polyphase ConvTranspose1d & Metal fused kernels.

All modules preserve the exact parameter names and shapes of standard mlx.nn layers
so pretrained/fine-tuned checkpoints load without modification and autograd works
identically for both training and inference.
"""
from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn

__all__ = [
    "PolyphaseConvTranspose1d",
    "FastDepthwiseConv1d",
    "FastGroupedConv1d",
    "fused_add_dwconv1d",
    "fused_add_gated_act",
    "fused_instancenorm_gelu_fp16",
    "fast_conv1d_with_vjp",
    "fused_resblock_pair_fp16",
    "fused_lrelu_conv1d_fp16",
    "fused_lrelu_conv1d_add_fp16",
]


class PolyphaseConvTranspose1d(nn.Module):
    """Exact algebraic polyphase reformulation of ConvTranspose1d.

    For K == 2 * S, S even, and P == S // 2 (satisfied by all NSF-HiFiGAN, SoVITS,
    and RVC upsampling layers), ConvTranspose1d(x, W, stride=S, padding=P) is
    mathematically identical to a single stride-1 Conv1d(k=3, pad=1) with S*Cout
    output channels followed by reshape(B, T * S, Cout):
      - No zero-insertion / scattered output writes
      - 5-7x faster on Apple Silicon MLX
      - Drop-in weight layout (Cout, K, Cin) + optional bias (Cout,)
      - Fully differentiable for training and zero-calibration for fine-tuned weights
    Falls back to mx.conv_transpose1d for other (K, S, P) configurations.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        output_padding: int = 0,
        bias: bool = True,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.output_padding = output_padding

        scale = math.sqrt(1.0 / (in_channels * kernel_size))
        self.weight = mx.random.uniform(
            low=-scale,
            high=scale,
            shape=(out_channels, kernel_size, in_channels),
        )
        if bias:
            self.bias = mx.zeros((out_channels,))

        self._use_polyphase = (
            dilation == 1
            and output_padding == 0
            and stride >= 2
            and (stride % 2 == 0)
            and kernel_size == 2 * stride
            and padding == stride // 2
        )

    def _polyphase_weight(self) -> mx.array:
        S = self.stride
        H = S // 2
        Cout = self.out_channels
        Cin = self.in_channels
        W_t = self.weight.transpose(1, 0, 2)  # [2*S, Cout, Cin]
        zeros = mx.zeros((H, Cout, Cin), dtype=W_t.dtype)
        w0 = mx.concatenate([W_t[3 * H : 4 * H], zeros], axis=0)
        w1 = W_t[H : 3 * H]
        w2 = mx.concatenate([zeros, W_t[0:H]], axis=0)
        return mx.stack([w0, w1, w2], axis=2).reshape(S * Cout, 3, Cin)

    def __call__(self, x: mx.array) -> mx.array:
        if self._use_polyphase:
            B, T, _ = x.shape
            w_poly = self._polyphase_weight()
            y = mx.conv1d(x, w_poly, stride=1, padding=1)
            y = y.reshape(B, T * self.stride, self.out_channels)
        else:
            y = mx.conv_transpose1d(
                x,
                self.weight,
                stride=self.stride,
                padding=self.padding,
                dilation=self.dilation,
                output_padding=self.output_padding,
            )
        if "bias" in self:
            y = y + self.bias
        return y


# ---------------------------------------------------------------------------
# Hand-written Metal SIMD-Matrix Fused ResBlock Kernels (Apple Silicon fp16)
# ---------------------------------------------------------------------------

_METAL_HEADER = """
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
"""

# 1) Full fused ResBlock1 pair for small channels C in {16, 32}:
#    out = x + conv2(lrelu(conv1(lrelu(x)) + b1)) + b2
#    Zero intermediate DRAM traffic; uses simdgroup_half8x8 + threadgroup SRAM tiling.
_SRC_RESBLOCK_PAIR_SMALL = """
constexpr uint BM = 64;
constexpr uint PAD1 = (K / 2) * D;
constexpr uint PAD2 = K / 2;
constexpr uint T_H = BM + 2 * PAD2;
constexpr uint SG_HM = (T_H <= 64) ? 2 : 3;
constexpr uint T_H_AL = SG_HM * 32;
constexpr uint T_X = T_H_AL + 2 * PAD1;
constexpr uint N_TILES = C / 8;
constexpr uint C4 = C / 4;
constexpr uint W_V4 = C * C4;

uint tid = thread_position_in_threadgroup.x;
uint sg = tid / 32;
uint tg_t = threadgroup_position_in_grid.x;
uint b = threadgroup_position_in_grid.y;

int T_len = (int)x_shape[1];
int t_base = (int)(tg_t * BM);
int t_h_base = t_base - (int)PAD2;

device const half4* x_b4 = (device const half4*)(x + (size_t)b * T_len * C);
device half4* out_b4 = (device half4*)(out + (size_t)b * T_len * C);
device const half4* w1_4 = (device const half4*)w1;
device const half4* w2_4 = (device const half4*)w2;
device const half4* b1_4 = (device const half4*)b1;
device const half4* b2_4 = (device const half4*)b2;

threadgroup half sh_x[T_X * C];
threadgroup half sh_h[T_H_AL * C];
threadgroup half sh_w[C * C];

threadgroup half4* sh_x4 = (threadgroup half4*)sh_x;
threadgroup half4* sh_h4 = (threadgroup half4*)sh_h;
threadgroup half4* sh_w4 = (threadgroup half4*)sh_w;

uint x_v4 = T_X * C4;
for (uint idx = tid; idx < x_v4; idx += 128) {
    uint t_off = idx / C4;
    uint c4 = idx % C4;
    int t_src = t_h_base - (int)PAD1 + (int)t_off;
    half4 v = half4(0.0h);
    if (t_src >= 0 && t_src < T_len) {
        v = x_b4[(size_t)t_src * C4 + c4];
        v = select(v * half4(0.1h), v, v > half4(0.0h));
    }
    sh_x4[idx] = v;
}

simdgroup_half8x8 acc1[SG_HM][N_TILES];
#pragma unroll
for (uint m = 0; m < SG_HM; ++m)
    #pragma unroll
    for (uint n = 0; n < N_TILES; ++n)
        acc1[m][n] = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));

uint sg_h_off = sg * (SG_HM * 8);
for (uint k = 0; k < K; ++k) {
    for (uint idx = tid; idx < W_V4; idx += 128) {
        uint co = idx / C4;
        uint ci4 = idx % C4;
        sh_w4[idx] = w1_4[(size_t)co * (K * C4) + k * C4 + ci4];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint t_row = sg_h_off + k * D;
    #pragma unroll
    for (uint ki = 0; ki < N_TILES; ++ki) {
        simdgroup_half8x8 a[SG_HM];
        #pragma unroll
        for (uint m = 0; m < SG_HM; ++m)
            simdgroup_load(a[m], sh_x + (t_row + m * 8) * C + ki * 8, C);
        #pragma unroll
        for (uint n = 0; n < N_TILES; ++n) {
            simdgroup_half8x8 bmat;
            simdgroup_load(bmat, sh_w + (n * 8) * C + ki * 8, C, ulong2(0, 0), true);
            #pragma unroll
            for (uint m = 0; m < SG_HM; ++m)
                simdgroup_multiply_accumulate(acc1[m][n], a[m], bmat, acc1[m][n]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

#pragma unroll
for (uint m = 0; m < SG_HM; ++m)
    #pragma unroll
    for (uint n = 0; n < N_TILES; ++n)
        simdgroup_store(acc1[m][n], sh_h + (sg_h_off + m * 8) * C + n * 8, C);
threadgroup_barrier(mem_flags::mem_threadgroup);

uint h_v4 = T_H * C4;
for (uint idx = tid; idx < h_v4; idx += 128) {
    uint t_off = idx / C4;
    uint c4 = idx % C4;
    int t_h = t_h_base + (int)t_off;
    half4 v = half4(0.0h);
    if (t_h >= 0 && t_h < T_len) {
        v = sh_h4[idx] + b1_4[c4];
        v = select(v * half4(0.1h), v, v > half4(0.0h));
    }
    sh_h4[idx] = v;
}

simdgroup_half8x8 acc2[2][N_TILES];
#pragma unroll
for (uint m = 0; m < 2; ++m)
    #pragma unroll
    for (uint n = 0; n < N_TILES; ++n)
        acc2[m][n] = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));

uint sg_o_off = sg * 16;
for (uint k = 0; k < K; ++k) {
    for (uint idx = tid; idx < W_V4; idx += 128) {
        uint co = idx / C4;
        uint ci4 = idx % C4;
        sh_w4[idx] = w2_4[(size_t)co * (K * C4) + k * C4 + ci4];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint t_row = sg_o_off + k;
    #pragma unroll
    for (uint ki = 0; ki < N_TILES; ++ki) {
        simdgroup_half8x8 a0, a1;
        simdgroup_load(a0, sh_h + (t_row + 0) * C + ki * 8, C);
        simdgroup_load(a1, sh_h + (t_row + 8) * C + ki * 8, C);
        #pragma unroll
        for (uint n = 0; n < N_TILES; ++n) {
            simdgroup_half8x8 bmat;
            simdgroup_load(bmat, sh_w + (n * 8) * C + ki * 8, C, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc2[0][n], a0, bmat, acc2[0][n]);
            simdgroup_multiply_accumulate(acc2[1][n], a1, bmat, acc2[1][n]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

#pragma unroll
for (uint m = 0; m < 2; ++m)
    #pragma unroll
    for (uint n = 0; n < N_TILES; ++n)
        simdgroup_store(acc2[m][n], sh_x + (sg_o_off + m * 8) * C + n * 8, C);
threadgroup_barrier(mem_flags::mem_threadgroup);

uint o_v4 = BM * C4;
for (uint idx = tid; idx < o_v4; idx += 128) {
    uint t_off = idx / C4;
    uint c4 = idx % C4;
    int t_dst = t_base + (int)t_off;
    if (t_dst < T_len) {
        out_b4[(size_t)t_dst * C4 + c4] = sh_x4[idx] + b2_4[c4] + x_b4[(size_t)t_dst * C4 + c4];
    }
}
"""

# 2) Fused LeakyReLU + dilated Conv1d + bias (+ optional residual) for C % 64 == 0:
#    BM=64, BN=64, BK=32, 4 simdgroups (2x2 -> 32x32 each), zero inner-K barrier.
_SRC_LRELU_CONV1D_LARGE_BODY = """
constexpr uint BM = 64;
constexpr uint BN = 64;
constexpr uint BK = 32;
constexpr uint PAD = (K / 2) * D;
constexpr uint T_TILE = BM + 2 * PAD;
constexpr uint C4 = C / 4;
constexpr uint BK4 = BK / 4;
constexpr uint BN4 = BN / 4;

uint tid = thread_position_in_threadgroup.x;
uint sg = tid / 32;
uint sg_m = sg / 2;
uint sg_n = sg % 2;

uint tg_n = threadgroup_position_in_grid.x;
uint tg_t = threadgroup_position_in_grid.y;
uint b = threadgroup_position_in_grid.z;

int T_len = (int)x_shape[1];
int t_base = (int)(tg_t * BM);
uint co_base = tg_n * BN;

device const half4* x_b4 = (device const half4*)(x + (size_t)b * T_len * C);
device half4* out_b4 = (device half4*)(out + (size_t)b * T_len * C);
device const half4* bias4 = (device const half4*)bias;
__RES_PTR_DECL__

threadgroup half sh_x[T_TILE * BK];
threadgroup half4* sh_x4 = (threadgroup half4*)sh_x;

simdgroup_half8x8 acc[4][4];
#pragma unroll
for (uint m = 0; m < 4; ++m)
    #pragma unroll
    for (uint n = 0; n < 4; ++n)
        acc[m][n] = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));

constexpr uint X_V4 = T_TILE * BK4;

for (uint ci_base = 0; ci_base < C; ci_base += BK) {
    uint ci4_base = ci_base / 4;
    for (uint idx = tid; idx < X_V4; idx += 128) {
        uint t_off = idx / BK4;
        uint k4 = idx % BK4;
        int t_src = t_base - (int)PAD + (int)t_off;
        half4 v = half4(0.0h);
        if (t_src >= 0 && t_src < T_len) {
            v = x_b4[(size_t)t_src * C4 + ci4_base + k4];
            v = select(v * half4(0.1h), v, v > half4(0.0h));
        }
        sh_x4[idx] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_off = co_base + sg_n * 32;
    for (uint k = 0; k < K; ++k) {
        uint t_row = sg_m * 32 + k * D;
        #pragma unroll
        for (uint ki = 0; ki < 4; ++ki) {
            simdgroup_half8x8 a0, a1, a2, a3;
            simdgroup_load(a0, sh_x + (t_row + 0) * BK + ki * 8, BK);
            simdgroup_load(a1, sh_x + (t_row + 8) * BK + ki * 8, BK);
            simdgroup_load(a2, sh_x + (t_row + 16) * BK + ki * 8, BK);
            simdgroup_load(a3, sh_x + (t_row + 24) * BK + ki * 8, BK);
            #pragma unroll
            for (uint n = 0; n < 4; ++n) {
                simdgroup_half8x8 bmat;
                simdgroup_load(bmat, w + (size_t)(n_off + n * 8) * (K * C) + k * C + (ci_base + ki * 8), K * C, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc[0][n], a0, bmat, acc[0][n]);
                simdgroup_multiply_accumulate(acc[1][n], a1, bmat, acc[1][n]);
                simdgroup_multiply_accumulate(acc[2][n], a2, bmat, acc[2][n]);
                simdgroup_multiply_accumulate(acc[3][n], a3, bmat, acc[3][n]);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

for (uint p = 0; p < 2; ++p) {
    if (sg_m == p) {
        #pragma unroll
        for (uint m = 0; m < 4; ++m)
            #pragma unroll
            for (uint n = 0; n < 4; ++n)
                simdgroup_store(acc[m][n], sh_x + (m * 8) * BN + (sg_n * 32 + n * 8), BN);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr uint P_V4 = 32 * BN4;
    for (uint idx = tid; idx < P_V4; idx += 128) {
        uint t_off = p * 32 + (idx / BN4);
        uint n4 = idx % BN4;
        int t_dst = t_base + (int)t_off;
        if (t_dst < T_len) {
            size_t dst_idx = (size_t)t_dst * C4 + (co_base / 4) + n4;
            half4 v = sh_x4[idx] + bias4[(co_base / 4) + n4];
            __RES_ADD__
            out_b4[dst_idx] = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
"""

_K_PAIR_SMALL = None
_K_LARGE_NORES = None
_K_LARGE_RES = None


def _get_pair_small_kernel():
    global _K_PAIR_SMALL
    if _K_PAIR_SMALL is None:
        _K_PAIR_SMALL = mx.fast.metal_kernel(
            name="usvc_fused_resblock_pair_small_fp16",
            input_names=["x", "w1", "b1", "w2", "b2"],
            output_names=["out"],
            header=_METAL_HEADER,
            source=_SRC_RESBLOCK_PAIR_SMALL,
            compile_options={"math_mode": "fast"},
        )
    return _K_PAIR_SMALL


def _get_large_kernel(with_res: bool):
    global _K_LARGE_NORES, _K_LARGE_RES
    if with_res:
        if _K_LARGE_RES is None:
            src = (
                _SRC_LRELU_CONV1D_LARGE_BODY
                .replace("__RES_PTR_DECL__", "device const half4* res_b4 = (device const half4*)(res + (size_t)b * T_len * C);")
                .replace("__RES_ADD__", "v = v + res_b4[dst_idx];")
            )
            _K_LARGE_RES = mx.fast.metal_kernel(
                name="usvc_fused_lrelu_conv1d_add_large_fp16",
                input_names=["x", "w", "bias", "res"],
                output_names=["out"],
                header=_METAL_HEADER,
                source=src,
                compile_options={"math_mode": "fast"},
            )
        return _K_LARGE_RES
    else:
        if _K_LARGE_NORES is None:
            src = (
                _SRC_LRELU_CONV1D_LARGE_BODY
                .replace("__RES_PTR_DECL__", "")
                .replace("__RES_ADD__", "")
            )
            _K_LARGE_NORES = mx.fast.metal_kernel(
                name="usvc_fused_lrelu_conv1d_large_fp16",
                input_names=["x", "w", "bias"],
                output_names=["out"],
                header=_METAL_HEADER,
                source=src,
                compile_options={"math_mode": "fast"},
            )
        return _K_LARGE_NORES


def fused_resblock_pair_fp16(
    x: mx.array,
    w1: mx.array,
    b1: mx.array,
    w2: mx.array,
    b2: mx.array,
    dilation: int,
) -> mx.array:
    """Fused out = x + conv2(lrelu(conv1(lrelu(x)))) for fp16, C in {16, 32}."""
    B, T, C = x.shape
    K = int(w1.shape[1])
    grid_t = (T + 63) // 64
    return _get_pair_small_kernel()(
        inputs=[x, w1, b1, w2, b2],
        template=[("C", C), ("K", K), ("D", dilation)],
        grid=(grid_t * 128, B, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[mx.float16],
    )[0]


def fused_lrelu_conv1d_fp16(
    x: mx.array,
    w: mx.array,
    bias: mx.array,
    dilation: int,
) -> mx.array:
    """Fused out = conv1d(lrelu(x)) + bias for fp16, C % 64 == 0."""
    B, T, C = x.shape
    K = int(w.shape[1])
    grid_n = C // 64
    grid_t = (T + 63) // 64
    return _get_large_kernel(with_res=False)(
        inputs=[x, w, bias],
        template=[("C", C), ("K", K), ("D", dilation)],
        grid=(grid_n * 128, grid_t, B),
        threadgroup=(128, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[mx.float16],
    )[0]


def fused_lrelu_conv1d_add_fp16(
    x: mx.array,
    w: mx.array,
    bias: mx.array,
    res: mx.array,
    dilation: int,
) -> mx.array:
    """Fused out = conv1d(lrelu(x)) + bias + res for fp16, C % 64 == 0."""
    B, T, C = x.shape
    K = int(w.shape[1])
    grid_n = C // 64
    grid_t = (T + 63) // 64
    return _get_large_kernel(with_res=True)(
        inputs=[x, w, bias, res],
        template=[("C", C), ("K", K), ("D", dilation)],
        grid=(grid_n * 128, grid_t, B),
        threadgroup=(128, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[mx.float16],
    )[0]


# ---------------------------------------------------------------------------
# Fast Metal Depthwise Conv1d (groups == in_channels == out_channels)
# ---------------------------------------------------------------------------

_SRC_DWCONV1D = """
uint c = thread_position_in_grid.x;
uint t_blk = thread_position_in_grid.y;
uint b = thread_position_in_grid.z;
if (c >= C) return;

int T_len = (int)x_shape[1];
int t0 = (int)(t_blk * 4);
if (t0 >= T_len) return;

constexpr int PAD = (K / 2) * D;
device const T* x_b = x + (size_t)b * T_len * C + c;
device T* out_b = out + (size_t)b * T_len * C + c;
device const T* w_c = w + (size_t)c * K;
float bv = HAS_BIAS ? (float)bias[c] : 0.0f;

float acc0 = bv, acc1 = bv, acc2 = bv, acc3 = bv;
for (int k = 0; k < K; ++k) {
    float wk = (float)w_c[k];
    int base_t = t0 - PAD + k * D;
    if (base_t >= 0 && base_t < T_len) acc0 += (float)x_b[(size_t)base_t * C] * wk;
    if (base_t + 1 >= 0 && base_t + 1 < T_len) acc1 += (float)x_b[(size_t)(base_t + 1) * C] * wk;
    if (base_t + 2 >= 0 && base_t + 2 < T_len) acc2 += (float)x_b[(size_t)(base_t + 2) * C] * wk;
    if (base_t + 3 >= 0 && base_t + 3 < T_len) acc3 += (float)x_b[(size_t)(base_t + 3) * C] * wk;
}
out_b[(size_t)t0 * C] = (T)acc0;
if (t0 + 1 < T_len) out_b[(size_t)(t0 + 1) * C] = (T)acc1;
if (t0 + 2 < T_len) out_b[(size_t)(t0 + 2) * C] = (T)acc2;
if (t0 + 3 < T_len) out_b[(size_t)(t0 + 3) * C] = (T)acc3;
"""

_K_DWCONV1D = None
_K_DWCONV1D_NOBIAS = None


def _get_dwconv_kernel(has_bias: bool):
    global _K_DWCONV1D, _K_DWCONV1D_NOBIAS
    if has_bias:
        if _K_DWCONV1D is None:
            _K_DWCONV1D = mx.fast.metal_kernel(
                name="usvc_fast_dwconv1d",
                input_names=["x", "w", "bias"],
                output_names=["out"],
                source=_SRC_DWCONV1D,
                compile_options={"math_mode": "fast"},
            )
        return _K_DWCONV1D
    else:
        if _K_DWCONV1D_NOBIAS is None:
            _K_DWCONV1D_NOBIAS = mx.fast.metal_kernel(
                name="usvc_fast_dwconv1d_nobias",
                input_names=["x", "w"],
                output_names=["out"],
                source=_SRC_DWCONV1D.replace("(float)bias[c]", "0.0f"),
                compile_options={"math_mode": "fast"},
            )
        return _K_DWCONV1D_NOBIAS


_SRC_DWCONV_DW = """
uint cx = thread_position_in_threadgroup.x; // 0..31 contiguous channels
uint ty = thread_position_in_threadgroup.y; // 0..7 reduction workers
uint c = threadgroup_position_in_grid.x * 32 + cx;
uint k = threadgroup_position_in_grid.y;
if (c >= C || k >= K) return;

int B = (int)x_shape[0];
int T_len = (int)x_shape[1];
constexpr int PAD = (K / 2) * D;
int shift = (int)k * D - PAD;
int t_start = max(0, -shift);
int t_end = min(T_len, T_len - shift);
int n_valid = max(0, t_end - t_start);
int total = B * n_valid;

float acc = 0.0f;
for (int idx = (int)ty; idx < total; idx += 8) {
    int b = idx / n_valid;
    int t = t_start + (idx % n_valid);
    size_t dy_off = ((size_t)b * T_len + t) * C + c;
    size_t x_off  = ((size_t)b * T_len + (t + shift)) * C + c;
    acc += (float)dy[dy_off] * (float)x[x_off];
}

threadgroup float sh[8][32];
sh[ty][cx] = acc;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (ty == 0) {
    float s = 0.0f;
    for (uint i = 0; i < 8; ++i) s += sh[i][cx];
    dw[(size_t)c * K + k] = (T)s;
}
"""

_K_DWCONV_DW = None
_DWCONV_VJP_CACHE: dict[tuple[int, int, int], object] = {}


def _get_dwconv_dw_kernel():
    global _K_DWCONV_DW
    if _K_DWCONV_DW is None:
        _K_DWCONV_DW = mx.fast.metal_kernel(
            name="usvc_fast_dwconv1d_dw",
            input_names=["x", "dy"],
            output_names=["dw"],
            source=_SRC_DWCONV_DW,
            compile_options={"math_mode": "fast"},
        )
    return _K_DWCONV_DW


def _get_dwconv_train_op(C: int, K: int, D: int):
    key = (C, K, D)
    op = _DWCONV_VJP_CACHE.get(key)
    if op is not None:
        return op

    @mx.custom_function
    def _dw_op(x: mx.array, w: mx.array) -> mx.array:
        B, T, _ = x.shape
        gx = ((C + 63) // 64) * 64
        gy = (T + 3) // 4
        tg_y = min(4, gy) if gy > 0 else 1
        return _get_dwconv_kernel(False)(
            inputs=[x, w],
            template=[("T", x.dtype), ("C", C), ("K", K), ("D", D), ("HAS_BIAS", 0)],
            grid=(gx, gy, B),
            threadgroup=(64, tg_y, 1),
            output_shapes=[x.shape],
            output_dtypes=[x.dtype],
        )[0]

    @_dw_op.vjp
    def _dw_vjp(primals, cotangent, output):
        x, w = primals
        dy = cotangent
        B, T, _ = x.shape
        gx = ((C + 63) // 64) * 64
        gy = (T + 3) // 4
        tg_y = min(4, gy) if gy > 0 else 1
        dx = _get_dwconv_kernel(False)(
            inputs=[dy, w[:, ::-1, :]],
            template=[("T", dy.dtype), ("C", C), ("K", K), ("D", D), ("HAS_BIAS", 0)],
            grid=(gx, gy, B),
            threadgroup=(64, tg_y, 1),
            output_shapes=[x.shape],
            output_dtypes=[x.dtype],
        )[0]
        gx_w = ((C + 31) // 32) * 32
        dw = _get_dwconv_dw_kernel()(
            inputs=[x, dy],
            template=[("T", x.dtype), ("C", C), ("K", K), ("D", D)],
            grid=(gx_w, K * 8, 1),
            threadgroup=(32, 8, 1),
            output_shapes=[w.shape],
            output_dtypes=[w.dtype],
        )[0]
        return dx, dw

    _DWCONV_VJP_CACHE[key] = _dw_op
    return _dw_op


class FastDepthwiseConv1d(nn.Conv1d):
    """Drop-in replacement for depthwise nn.Conv1d(C, C, K, groups=C, padding=(K//2)*D, dilation=D).

    Uses a custom coalesced Metal kernel for both inference (2x-5.2x faster) and training
    (via custom VJP: 1.4x-3.9x faster backward, fp32 err_x ~1e-7).
    """

    def __call__(self, x: mx.array) -> mx.array:
        if (
            self.stride == 1
            and self.groups == x.shape[-1]
            and self.weight.shape[0] == x.shape[-1]
            and (self.weight.shape[1] % 2 == 1)
            and self.padding == (self.weight.shape[1] // 2) * self.dilation
            and x.dtype == self.weight.dtype
        ):
            B, T, C = x.shape
            K = int(self.weight.shape[1])
            D = int(self.dilation)
            has_bias = "bias" in self
            if self.training:
                y = _get_dwconv_train_op(C, K, D)(x, self.weight)
                return y + self.bias if has_bias else y
            gx = ((C + 63) // 64) * 64
            gy = (T + 3) // 4
            tg_y = min(4, gy) if gy > 0 else 1
            inputs = [x, self.weight, self.bias] if has_bias else [x, self.weight]
            return _get_dwconv_kernel(has_bias)(
                inputs=inputs,
                template=[("T", x.dtype), ("C", C), ("K", K), ("D", D), ("HAS_BIAS", 1 if has_bias else 0)],
                grid=(gx, gy, B),
                threadgroup=(64, tg_y, 1),
                output_shapes=[x.shape],
                output_dtypes=[x.dtype],
            )[0]
        return super().__call__(x)


_SRC_ADD_DWCONV1D = """
uint c = thread_position_in_grid.x;
uint t_blk = thread_position_in_grid.y;
uint b = thread_position_in_grid.z;
if (c >= C) return;

int T_len = (int)x_shape[1];
int t0 = (int)(t_blk * 4);
if (t0 >= T_len) return;

constexpr int PAD = (K / 2) * D;
device const T* x_b = x + (size_t)b * T_len * C + c;
device const T* c_b = cond + (size_t)b * T_len * C + c;
device T* out_b = out + (size_t)b * T_len * C + c;
device const T* w_c = w + (size_t)c * K;
float sv = (float)step[(size_t)b * C + c];
float bv = (float)bias[c];

float acc0 = bv, acc1 = bv, acc2 = bv, acc3 = bv;
for (int k = 0; k < K; ++k) {
    float wk = (float)w_c[k];
    int base_t = t0 - PAD + k * D;
    if (base_t >= 0 && base_t < T_len) {
        size_t o = (size_t)base_t * C;
        acc0 += ((float)x_b[o] + (float)c_b[o] + sv) * wk;
    }
    if (base_t + 1 >= 0 && base_t + 1 < T_len) {
        size_t o = (size_t)(base_t + 1) * C;
        acc1 += ((float)x_b[o] + (float)c_b[o] + sv) * wk;
    }
    if (base_t + 2 >= 0 && base_t + 2 < T_len) {
        size_t o = (size_t)(base_t + 2) * C;
        acc2 += ((float)x_b[o] + (float)c_b[o] + sv) * wk;
    }
    if (base_t + 3 >= 0 && base_t + 3 < T_len) {
        size_t o = (size_t)(base_t + 3) * C;
        acc3 += ((float)x_b[o] + (float)c_b[o] + sv) * wk;
    }
}
out_b[(size_t)t0 * C] = (T)acc0;
if (t0 + 1 < T_len) out_b[(size_t)(t0 + 1) * C] = (T)acc1;
if (t0 + 2 < T_len) out_b[(size_t)(t0 + 2) * C] = (T)acc2;
if (t0 + 3 < T_len) out_b[(size_t)(t0 + 3) * C] = (T)acc3;
"""

_K_ADD_DWCONV1D = None


def fused_add_dwconv1d(
    x: mx.array,
    cond: mx.array,
    step: mx.array,
    w: mx.array,
    bias: mx.array,
    dilation: int,
) -> mx.array:
    """Fused dwconv1d(x + cond + step[:, None, :], w, bias, dilation=D) for ConvNeXtBlock."""
    global _K_ADD_DWCONV1D
    if _K_ADD_DWCONV1D is None:
        _K_ADD_DWCONV1D = mx.fast.metal_kernel(
            name="usvc_fused_add_dwconv1d",
            input_names=["x", "cond", "step", "w", "bias"],
            output_names=["out"],
            source=_SRC_ADD_DWCONV1D,
            compile_options={"math_mode": "fast"},
        )
    B, T, C = x.shape
    K = int(w.shape[1])
    gx = ((C + 63) // 64) * 64
    gy = (T + 3) // 4
    tg_y = min(4, gy) if gy > 0 else 1
    step_2d = step.reshape(B, C)
    return _K_ADD_DWCONV1D(
        inputs=[x, cond, step_2d, w, bias],
        template=[("T", x.dtype), ("C", C), ("K", K), ("D", int(dilation))],
        grid=(gx, gy, B),
        threadgroup=(64, tg_y, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )[0]


# ---------------------------------------------------------------------------
# Fused WaveNet Gated Activation: sigmoid(a[:C]+b[:C]) * tanh(a[C:]+b[C:])
# ---------------------------------------------------------------------------

_SRC_ADD_GATED_ACT = """
uint idx = thread_position_in_grid.x;
uint total = (uint)(a_shape[0] * a_shape[1] * C);
if (idx >= total) return;
uint c = idx % C;
uint bt = idx / C;
size_t base = (size_t)bt * (2 * C);
float g = (float)a[base + c] + (float)b[base + c];
float f = (float)a[base + C + c] + (float)b[base + C + c];
float sig = 1.0f / (1.0f + exp(-clamp(g, -20.0f, 20.0f)));
float th = tanh(clamp(f, -15.0f, 15.0f));
out[idx] = (T)(sig * th);
"""

_K_ADD_GATED_ACT = None


def fused_add_gated_act(a: mx.array, b: mx.array) -> mx.array:
    """Fused sigmoid(a[..., :C] + b[..., :C]) * tanh(a[..., C:] + b[..., C:]) for WaveNet."""
    global _K_ADD_GATED_ACT
    if _K_ADD_GATED_ACT is None:
        _K_ADD_GATED_ACT = mx.fast.metal_kernel(
            name="usvc_fused_add_gated_act",
            input_names=["a", "b"],
            output_names=["out"],
            source=_SRC_ADD_GATED_ACT,
            compile_options={"math_mode": "fast"},
        )
    B, T, C2 = a.shape
    C = C2 // 2
    total = B * T * C
    return _K_ADD_GATED_ACT(
        inputs=[a, b],
        template=[("T", a.dtype), ("C", C)],
        grid=(((total + 255) // 256) * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(B, T, C)],
        output_dtypes=[a.dtype],
    )[0]


# ---------------------------------------------------------------------------
# Fused InstanceNorm (GroupNorm(C, C)) + GELU Metal Kernel (ContentVec CNN[0])
# ---------------------------------------------------------------------------

_SRC_INSTANCENORM_GELU = """
uint cx = thread_position_in_threadgroup.x; // 0..31 (contiguous channels)
uint ty = thread_position_in_threadgroup.y; // 0..15 (T-stride workers)
uint c_base = threadgroup_position_in_grid.x * 32;
uint b = threadgroup_position_in_grid.y;
uint c = c_base + cx;
if (c >= C) return;

uint T_len = x_shape[1];
int vl_raw = (int)valid_lens[b];
uint T_valid = (vl_raw > 0) ? min((uint)vl_raw, T_len) : 1u;
device const half* x_b = x + (size_t)b * T_len * C + c;
device half* out_b = out + (size_t)b * T_len * C + c;

float sum = 0.0f;
float sum2 = 0.0f;
for (uint t = ty; t < T_valid; t += 16) {
    float v = (float)x_b[(size_t)t * C];
    sum += v;
    sum2 += v * v;
}

threadgroup float sh_s[16][32];
threadgroup float sh_s2[16][32];
sh_s[ty][cx] = sum;
sh_s2[ty][cx] = sum2;
threadgroup_barrier(mem_flags::mem_threadgroup);

if (ty == 0) {
    float ts = 0.0f, ts2 = 0.0f;
    for (uint i = 0; i < 16; ++i) { ts += sh_s[i][cx]; ts2 += sh_s2[i][cx]; }
    float mean = ts / (float)T_valid;
    float var = max(ts2 / (float)T_valid - mean * mean, 0.0f);
    sh_s[0][cx] = mean;
    sh_s2[0][cx] = rsqrt(var + 1e-5f);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

float mean = sh_s[0][cx];
float inv_std = sh_s2[0][cx];
float w = (float)weight[c] * inv_std;
float bi = (float)bias[c] - mean * w;

for (uint t = ty; t < T_len; t += 16) {
    half res = half(0.0h);
    if (t < T_valid) {
        float v = (float)x_b[(size_t)t * C] * w + bi;
        float v_clamped = clamp(v, -10.0f, 10.0f);
        float arg = clamp(0.7978845608f * (v_clamped + 0.044715f * v_clamped * v_clamped * v_clamped), -10.0f, 10.0f);
        float g = (v > 10.0f) ? v : ((v < -10.0f) ? 0.0f : 0.5f * v * (1.0f + tanh(arg)));
        res = (half)g;
    }
    out_b[(size_t)t * C] = res;
}
"""

_K_IN_GELU = None


def fused_instancenorm_gelu_fp16(
    x: mx.array,
    weight: mx.array,
    bias: mx.array,
    valid_lens: mx.array | None = None,
) -> mx.array:
    """Fused masked GroupNorm(C, C) + GELU for NLC fp16 tensors (ContentVec CNN[0])."""
    global _K_IN_GELU
    if _K_IN_GELU is None:
        _K_IN_GELU = mx.fast.metal_kernel(
            name="usvc_fused_instancenorm_gelu_fp16",
            input_names=["x", "weight", "bias", "valid_lens"],
            output_names=["out"],
            source=_SRC_INSTANCENORM_GELU,
            compile_options={"math_mode": "fast"},
        )
    B, T, C = x.shape
    if valid_lens is None:
        vl = mx.full((B,), T, dtype=mx.int32)
    else:
        vl = valid_lens.astype(mx.int32)
    gx = ((C + 31) // 32) * 32
    return _K_IN_GELU(
        inputs=[x, weight, bias, vl],
        template=[("C", C)],
        grid=(gx, B * 16, 1),
        threadgroup=(32, 16, 1),
        output_shapes=[x.shape],
        output_dtypes=[mx.float16],
    )[0]


# ---------------------------------------------------------------------------
# Fast Custom VJP for Stride-1 Dilated Conv1d (2x-3.2x faster training bwd)
# ---------------------------------------------------------------------------

_CONV1D_VJP_CACHE: dict[tuple[int, int], object] = {}


def _get_fast_conv1d_op(padding: int, dilation: int):
    key = (padding, dilation)
    op = _CONV1D_VJP_CACHE.get(key)
    if op is not None:
        return op

    @mx.custom_function
    def _conv1d_op(x: mx.array, w: mx.array) -> mx.array:
        return mx.conv1d(x, w, stride=1, padding=padding, dilation=dilation)

    @_conv1d_op.vjp
    def _conv1d_vjp(primals, cotangent, output):
        x, w = primals
        dy = cotangent
        B, T, Cin = x.shape
        Cout, K, _ = w.shape
        # Exact dX via fast forward conv1d with flipped transposed kernel
        w_flip = w[:, ::-1, :].transpose(2, 1, 0)
        dx = mx.conv1d(dy, w_flip, stride=1, padding=padding, dilation=dilation)
        # Exact dW via GEMM per kernel tap:
        # C >= 32: zero-copy batched GEMM; C < 32: flattened GEMM for higher SIMD utilization
        if Cin >= 32 and Cout >= 32:
            dy_t = dy.transpose(0, 2, 1)  # [B, Cout, T]
            dw_list = []
            for k in range(K):
                shift = k * dilation - padding
                if shift == 0:
                    dw_k = mx.sum(dy_t @ x, axis=0)
                elif shift > 0:
                    dw_k = mx.sum(dy_t[:, :, :-shift] @ x[:, shift:, :], axis=0)
                else:
                    s = -shift
                    dw_k = mx.sum(dy_t[:, :, s:] @ x[:, :-s, :], axis=0)
                dw_list.append(dw_k)
        else:
            x_pad = mx.pad(x, [(0, 0), (padding, padding), (0, 0)])
            dy_2d = dy.reshape(B * T, Cout).T
            dw_list = [
                dy_2d @ x_pad[:, k * dilation : k * dilation + T, :].reshape(B * T, Cin)
                for k in range(K)
            ]
        dw = mx.stack(dw_list, axis=1)
        return dx, dw

    _CONV1D_VJP_CACHE[key] = _conv1d_op
    return _conv1d_op


def fast_conv1d_with_vjp(
    x: mx.array,
    w: mx.array,
    bias: mx.array | None,
    padding: int,
    dilation: int,
) -> mx.array:
    """Stride-1 (dilated) Conv1d with exact fast VJP (2x-3.2x faster backward on MLX)."""
    y = _get_fast_conv1d_op(padding, dilation)(x, w)
    return y + bias if bias is not None else y


# ---------------------------------------------------------------------------
# Fast Metal Grouped Conv1d dX Custom VJP (4.6x-6.0x faster DiscriminatorS bwd)
# ---------------------------------------------------------------------------

_SRC_GCONV1D_DX = """
uint c_in = thread_position_in_grid.x;
uint t_in = thread_position_in_grid.y;
uint b    = thread_position_in_grid.z;
if (c_in >= C_IN) return;
uint T_in = x_shape[1];
if (t_in >= T_in) return;

uint T_out = dy_shape[1];
uint g = c_in / C_IN_G;
uint ci = c_in % C_IN_G;
uint co_base = g * C_OUT_G;

int m = (int)t_in + P;
int r = m % S;
if (r < 0) r += S;

device const T* dy_b = dy + (size_t)b * T_out * C_OUT + co_base;
float acc = 0.0f;

for (int k = r; k < K; k += S) {
    int t_out = (m - k) / S;
    if (t_out >= 0 && t_out < (int)T_out) {
        device const T* dy_t = dy_b + (size_t)t_out * C_OUT;
        for (uint co = 0; co < C_OUT_G; ++co) {
            float dv = (float)dy_t[co];
            float wv = (float)w[((size_t)(co_base + co) * K + k) * C_IN_G + ci];
            acc += dv * wv;
        }
    }
}
dx[((size_t)b * T_in + t_in) * C_IN + c_in] = (T)acc;
"""

_K_GCONV1D_DX = None
_GCONV_VJP_CACHE: dict[tuple[int, int, int, int, int, int], object] = {}


def _get_gconv1d_dx_kernel():
    global _K_GCONV1D_DX
    if _K_GCONV1D_DX is None:
        _K_GCONV1D_DX = mx.fast.metal_kernel(
            name="usvc_fast_gconv1d_dx",
            input_names=["dy", "w", "x"],
            output_names=["dx"],
            source=_SRC_GCONV1D_DX,
            compile_options={"math_mode": "fast"},
        )
    return _K_GCONV1D_DX


def _get_fast_gconv1d_op(c_in: int, c_out: int, k: int, s: int, p: int, g: int):
    key = (c_in, c_out, k, s, p, g)
    op = _GCONV_VJP_CACHE.get(key)
    if op is not None:
        return op

    @mx.custom_function
    def _gconv_op(x: mx.array, w: mx.array) -> mx.array:
        return mx.conv1d(x, w, stride=s, padding=p, groups=g)

    @_gconv_op.vjp
    def _gconv_vjp(primals, cotangent, output):
        x, w = primals
        dy = cotangent
        B, T_in, _ = x.shape
        gx = ((c_in + 31) // 32) * 32
        gy = ((T_in + 7) // 8) * 8
        dx = _get_gconv1d_dx_kernel()(
            inputs=[dy, w, x],
            template=[
                ("T", x.dtype),
                ("C_IN", c_in),
                ("C_OUT", c_out),
                ("C_IN_G", c_in // g),
                ("C_OUT_G", c_out // g),
                ("K", k),
                ("S", s),
                ("P", p),
            ],
            grid=(gx, gy, B),
            threadgroup=(32, 8, 1),
            output_shapes=[x.shape],
            output_dtypes=[x.dtype],
        )[0]
        _, dw_list = mx.vjp(lambda w_: mx.conv1d(x, w_, stride=s, padding=p, groups=g), [w], [dy])
        return dx, dw_list[0]

    _GCONV_VJP_CACHE[key] = _gconv_op
    return _gconv_op


class FastGroupedConv1d(nn.Conv1d):
    """Drop-in replacement for grouped nn.Conv1d with fast Metal dX VJP (4.6x-6.0x faster bwd)."""

    def __call__(self, x: mx.array) -> mx.array:
        if self.training and self.groups > 1 and self.dilation == 1 and x.dtype == self.weight.dtype:
            c_in = int(x.shape[-1])
            c_out = int(self.weight.shape[0])
            k = int(self.weight.shape[1])
            y = _get_fast_gconv1d_op(c_in, c_out, k, int(self.stride), int(self.padding), int(self.groups))(x, self.weight)
            return y + self.bias if "bias" in self else y
        return super().__call__(x)


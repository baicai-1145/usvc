// Depthwise Conv1d CUDA kernels optimized for long kernels (k31/k7) on sm86.
//
// Layout: x [B, C, T] contiguous, one channel is a contiguous time series.
// fwd:  y[b,c,t] = bias[c] + sum_k x[b,c,t+(k-K/2)] * w[c,k]            (zero pad)
// dgrad: dx[b,c,t] = sum_k dy[b,c,t-(k-K/2)] * w[c,k]
// wgrad: dw[c,k] = sum_{b,t} dy[b,c,t] * x[b,c,t+(k-K/2)]
//
// fp32 accumulation everywhere, bf16/fp32 io. x/dy tiles are staged in shared
// memory with halo so every DRAM byte is read once per tile.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define TPB 128

template <typename scalar_t>
__device__ __forceinline__ float ldg_f(const scalar_t* p);

template <>
__device__ __forceinline__ float ldg_f<float>(const float* p) { return __ldg(p); }
template <>
__device__ __forceinline__ float ldg_f<at::BFloat16>(const at::BFloat16* p) {
    return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(p));
}
template <>
__device__ __forceinline__ float ldg_f<double>(const double* p) { return (float)__ldg(p); }
template <>
__device__ __forceinline__ float ldg_f<at::Half>(const at::Half* p) {
    return __half2float(*reinterpret_cast<const __half*>(p));
}

template <typename scalar_t>
__device__ __forceinline__ scalar_t st_f(float v);

template <>
__device__ __forceinline__ float st_f<float>(float v) { return v; }
template <>
__device__ __forceinline__ at::BFloat16 st_f<at::BFloat16>(float v) {
    __nv_bfloat16 h = __float2bfloat16(v);
    return *reinterpret_cast<at::BFloat16*>(&h);
}
template <>
__device__ __forceinline__ double st_f<double>(float v) { return (double)v; }
template <>
__device__ __forceinline__ at::Half st_f<at::Half>(float v) {
    __half h = __float2half(v);
    return *reinterpret_cast<at::Half*>(&h);
}

// ---------------- forward ----------------
// block: TPB threads each producing one output position (tile size = TPB)
// smem holds tile [t0 - halo, t0 + TPB + halo)
template <typename scalar_t>
__global__ void dwconv_fwd_kernel(const scalar_t* __restrict__ x,
                                  const scalar_t* __restrict__ w,
                                  const scalar_t* __restrict__ bias,
                                  scalar_t* __restrict__ y,
                                  int C, int T, int K, int dil) {
    extern __shared__ float smem[];
    const int halo = (K / 2) * dil;
    const int b = blockIdx.y;
    const int c = blockIdx.z;
    const int t0 = blockIdx.x * TPB;
    const long base = ((long)b * C + c) * T;

    // cooperative load of the haloed tile, zero-filled outside [0, T)
    const int tile_lo = t0 - halo;
    const int tile_len = TPB + 2 * halo;
    for (int i = threadIdx.x; i < tile_len; i += TPB) {
        int tt = tile_lo + i;
        float v = 0.f;
        if (tt >= 0 && tt < T) v = ldg_f(x + base + tt);
        smem[i] = v;
    }
    __syncthreads();

    const int t = t0 + threadIdx.x;
    if (t >= T) return;
    float acc = 0.f;
    const int sc = threadIdx.x;  // position in smem of x[t - halo] is sc (since tile_lo = t0 - halo)
    for (int k = 0; k < K; ++k) {
        float wv = ldg_f(w + c * K + k);
        acc += smem[sc + k * dil] * wv;
    }
    if (bias != nullptr) acc += ldg_f(bias + c);
    y[base + t] = st_f<scalar_t>(acc);
}

// ---------------- dgrad ----------------
// dx[t] = sum_k dy[t - (k-K/2)*dil] * w[k]; same halo structure shifted the other way.
template <typename scalar_t>
__global__ void dwconv_dgrad_kernel(const scalar_t* __restrict__ dy,
                                    const scalar_t* __restrict__ w,
                                    scalar_t* __restrict__ dx,
                                    int C, int T, int K, int dil) {
    extern __shared__ float smem[];
    const int halo = (K / 2) * dil;
    const int b = blockIdx.y;
    const int c = blockIdx.z;
    const int t0 = blockIdx.x * TPB;
    const long base = ((long)b * C + c) * T;

    const int tile_lo = t0 - halo;
    const int tile_len = TPB + 2 * halo;
    for (int i = threadIdx.x; i < tile_len; i += TPB) {
        int tt = tile_lo + i;
        float v = 0.f;
        if (tt >= 0 && tt < T) v = ldg_f(dy + base + tt);
        smem[i] = v;
    }
    __syncthreads();

    const int t = t0 + threadIdx.x;
    if (t >= T) return;
    float acc = 0.f;
    // dx[t] = sum_k dy[t-(k-H)d]*w[k]; in the haloed smem window (pos of time tt is
    // tt-t0+halo) the dy index for weight k lands at sc + (K-1-k)*dil. Iterating
    // j = K-1-k ascending preserves ascending-read order; weight index flips.
    const int sc = threadIdx.x;
    for (int j = 0; j < K; ++j) {
        float wv = ldg_f(w + c * K + (K - 1 - j));
        acc += smem[sc + j * dil] * wv;
    }
    dx[base + t] = st_f<scalar_t>(acc);
}

// ---------------- wgrad ----------------
// one block per (c, t-tile); threads = output positions, accumulate partial dw[K]
// in registers/smem across the tile then atomicAdd to dw[c, :].
// Layout note: dw is [C, K] fp32.
template <typename scalar_t>
__global__ void dwconv_wgrad_kernel(const scalar_t* __restrict__ dy,
                                    const scalar_t* __restrict__ x,
                                    float* __restrict__ dw,
                                    int B, int C, int T, int K, int dil) {
    extern __shared__ float smem[];  // [TILE + 2halo] dy/x are loaded per batch item on the fly
    const int halo = (K / 2) * dil;
    const int c = blockIdx.z;
    const int t0 = blockIdx.x * TPB;
    // accumulate per-thread partial sums for its strided positions
    // simpler scheme: thread k handles output weight position k%K is bad for K<TPB.
    // instead: each thread owns a time position; per-k accumulation in shared memory.
    // smem layout: [K] accumulators (fp32) — K <= 64 assumed padded to 64.
    float* accs = smem;                 // K floats
    float* xtile = smem + 64;           // tile of x with halo
    for (int i = threadIdx.x; i < K; i += TPB) accs[i] = 0.f;
    __syncthreads();

    const int t = t0 + threadIdx.x;
    for (int b = 0; b < B; ++b) {
        const long base = ((long)b * C + c) * T;
        // load haloed x tile for this batch item
        const int tile_lo = t0 - halo;
        const int tile_len = TPB + 2 * halo;
        for (int i = threadIdx.x; i < tile_len; i += TPB) {
            int tt = tile_lo + i;
            float v = 0.f;
            if (tt >= 0 && tt < T) v = ldg_f(x + base + tt);
            xtile[i] = v;
        }
        __syncthreads();
        if (t < T) {
            float dyv = ldg_f(dy + base + t);
            // contribution of dy[t] to dw[k] = dy[t] * x[t + (k-K/2)*dil]
            for (int k = 0; k < K; ++k) {
                atomicAdd(&accs[k], dyv * xtile[threadIdx.x + k * dil]);
            }
        }
        __syncthreads();
    }
    for (int i = threadIdx.x; i < K; i += TPB) {
        if (accs[i] != 0.f) atomicAdd(dw + c * K + i, accs[i]);
    }
}

// ---------------- host wrappers ----------------

torch::Tensor dwconv_fwd(torch::Tensor x, torch::Tensor w, c10::optional<torch::Tensor> bias,
                         int64_t dil) {
    TORCH_CHECK(x.is_contiguous() && w.is_contiguous(), "x/w must be contiguous [B,C,T]/[C,1,K]");
    const int B = x.size(0), C = x.size(1), T = x.size(2), K = w.size(2);
    auto y = torch::empty_like(x);
    const int halo = (K / 2) * (int)dil;
    const int tile_len = TPB + 2 * halo;
    dim3 grid((T + TPB - 1) / TPB, B, C);
    dim3 block(TPB);
    size_t smem = tile_len * sizeof(float);
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kBFloat16, at::kHalf, x.scalar_type(), "dwconv_fwd", [&] {
        using scalar_t_ = scalar_t;
        dwconv_fwd_kernel<scalar_t_><<<grid, block, smem, at::cuda::getCurrentCUDAStream()>>>(
            x.data_ptr<scalar_t_>(), w.data_ptr<scalar_t_>(),
            bias.has_value() ? bias->data_ptr<scalar_t_>() : nullptr,
            y.data_ptr<scalar_t_>(), C, T, K, (int)dil);
    });
    return y;
}

torch::Tensor dwconv_dgrad(torch::Tensor dy, torch::Tensor w, int64_t dil) {
    const int C = dy.size(1), T = dy.size(2), K = w.size(2), B = dy.size(0);
    auto dx = torch::empty_like(dy);
    const int halo = (K / 2) * (int)dil;
    const int tile_len = TPB + 2 * halo;
    dim3 grid((T + TPB - 1) / TPB, B, C);
    dim3 block(TPB);
    size_t smem = tile_len * sizeof(float);
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kBFloat16, at::kHalf, dy.scalar_type(), "dwconv_dgrad", [&] {
        using scalar_t_ = scalar_t;
        dwconv_dgrad_kernel<scalar_t_><<<grid, block, smem, at::cuda::getCurrentCUDAStream()>>>(
            dy.data_ptr<scalar_t_>(), w.data_ptr<scalar_t_>(), dx.data_ptr<scalar_t_>(), C, T, K, (int)dil);
    });
    return dx;
}

torch::Tensor dwconv_wgrad(torch::Tensor dy, torch::Tensor x, int64_t K, int64_t dil) {
    const int B = x.size(0), C = x.size(1), T = x.size(2);
    auto dw = torch::zeros({C, (long)K}, x.options().dtype(torch::kFloat));
    const int halo = (K / 2) * (int)dil;
    const int tile_len = TPB + 2 * halo;
    dim3 grid((T + TPB - 1) / TPB, 1, C);
    dim3 block(TPB);
    size_t smem = (64 + tile_len) * sizeof(float);
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kBFloat16, at::kHalf, x.scalar_type(), "dwconv_wgrad", [&] {
        using scalar_t_ = scalar_t;
        dwconv_wgrad_kernel<scalar_t_><<<grid, block, smem, at::cuda::getCurrentCUDAStream()>>>(
            dy.data_ptr<scalar_t_>(), x.data_ptr<scalar_t_>(), dw.data_ptr<float>(), B, C, T, (int)K, (int)dil);
    });
    return dw;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fwd", &dwconv_fwd, "depthwise conv1d fwd");
    m.def("dgrad", &dwconv_dgrad, "depthwise conv1d dgrad");
    m.def("wgrad", &dwconv_wgrad, "depthwise conv1d wgrad");
}

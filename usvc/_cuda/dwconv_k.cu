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

// ---------------- forward (ILP-blocked) ----------------
// Each block owns TILE = TPB*ILP output positions for one (b,c); every thread
// produces ILP outputs spaced TPB apart. The haloed x tile is staged in smem once;
// DRAM traffic is read-once write-once. ILP=4 keeps 128 threads busy with 4
// independent FMA chains (hides smem latency without more threads).
#define ILP 4
template <typename scalar_t>
__global__ void dwconv_fwd_kernel(const scalar_t* __restrict__ x,
                                  const scalar_t* __restrict__ w,
                                  const scalar_t* __restrict__ bias,
                                  scalar_t* __restrict__ y,
                                  int C, int T, int K, int dil) {
    extern __shared__ float smem[];
    const int halo = (K / 2) * dil;
    const int TILE = TPB * ILP;
    const int b = blockIdx.y;
    const int c = blockIdx.z;
    const int t0 = blockIdx.x * TILE;
    const long base = ((long)b * C + c) * T;

    const int tile_lo = t0 - halo;
    const int tile_len = TILE + 2 * halo;
    for (int i = threadIdx.x; i < tile_len; i += TPB) {
        int tt = tile_lo + i;
        float v = 0.f;
        if (tt >= 0 && tt < T) v = ldg_f(x + base + tt);
        smem[i] = v;
    }
    // stage the K weights in registers-friendly smem too (tiny)
    float* ws = smem + tile_len;
    for (int i = threadIdx.x; i < K; i += TPB) ws[i] = ldg_f(w + c * K + i);
    __syncthreads();

    float bv = (bias != nullptr) ? ldg_f(bias + c) : 0.f;
#pragma unroll
    for (int j = 0; j < ILP; ++j) {
        const int t = t0 + threadIdx.x + j * TPB;
        if (t >= T) continue;
        float acc = 0.f;
        const int sc = threadIdx.x + j * TPB;
        for (int k = 0; k < K; ++k) {
            acc += smem[sc + k * dil] * ws[k];
        }
        y[base + t] = st_f<scalar_t>(acc + bv);
    }
}

// same ILP-blocking for dgrad (identical structure, flipped weight order)
template <typename scalar_t>
__global__ void dwconv_dgrad_kernel(const scalar_t* __restrict__ dy,
                                    const scalar_t* __restrict__ w,
                                    scalar_t* __restrict__ dx,
                                    int C, int T, int K, int dil) {
    extern __shared__ float smem[];
    const int halo = (K / 2) * dil;
    const int TILE = TPB * ILP;
    const int b = blockIdx.y;
    const int c = blockIdx.z;
    const int t0 = blockIdx.x * TILE;
    const long base = ((long)b * C + c) * T;

    const int tile_lo = t0 - halo;
    const int tile_len = TILE + 2 * halo;
    for (int i = threadIdx.x; i < tile_len; i += TPB) {
        int tt = tile_lo + i;
        float v = 0.f;
        if (tt >= 0 && tt < T) v = ldg_f(dy + base + tt);
        smem[i] = v;
    }
    float* ws = smem + tile_len;
    for (int i = threadIdx.x; i < K; i += TPB) ws[i] = ldg_f(w + c * K + i);
    __syncthreads();

#pragma unroll
    for (int j = 0; j < ILP; ++j) {
        const int t = t0 + threadIdx.x + j * TPB;
        if (t >= T) continue;
        float acc = 0.f;
        const int sc = threadIdx.x + j * TPB;
        // dx[t] = sum_k dy[t-(k-H)d]*w[k]; smem index for weight k is sc + (K-1-k)*dil
        // iterate j ascending with flipped weight index for coalesced smem reads
        for (int jj = 0; jj < K; ++jj) {
            acc += smem[sc + jj * dil] * ws[K - 1 - jj];
        }
        dx[base + t] = st_f<scalar_t>(acc);
    }
}



// ---------------- wgrad ----------------
// grid: (c-tiles, k-tiles); block 128 threads. Each block owns TPAR=4 time positions
// per thread and sweeps the whole (B, T) plane for a single output (c, k-chunk),
// accumulating dy[t]*x[t+(k-H)d] in registers (no atomics until the very end).
// dy/x are read coalesced over time within each batch row; the k-loop reuses the
// x tile through L2/smem-scale reuse across the 4 k-positions per thread group.
#define TPAR 4
template <typename scalar_t>
__global__ void dwconv_wgrad_kernel(const scalar_t* __restrict__ dy,
                                    const scalar_t* __restrict__ x,
                                    float* __restrict__ dw,
                                    int B, int C, int T, int K, int dil) {
    const int halo = (K / 2) * dil;
    const int c = blockIdx.z;
    const int k0 = blockIdx.x * TPAR;
    // per-thread partials for up to TPAR k-positions
    float acc[TPAR];
#pragma unroll
    for (int i = 0; i < TPAR; ++i) acc[i] = 0.f;

    const int tid = threadIdx.x;
    for (int b = 0; b < B; ++b) {
        const long base = ((long)b * C + c) * T;
        for (int t = tid; t < T; t += TPB) {
            float dyv = ldg_f(dy + base + t);
#pragma unroll
            for (int i = 0; i < TPAR; ++i) {
                int k = k0 + i;
                if (k < K) {
                    int xs = t + (k - (K / 2)) * dil;
                    if (xs >= 0 && xs < T) acc[i] += dyv * ldg_f(x + base + xs);
                }
            }
        }
    }
    // reduce across threads in smem, then one atomic per (c,k)
    __shared__ float red[TPB];
#pragma unroll
    for (int i = 0; i < TPAR; ++i) {
        int k = k0 + i;
        if (k >= K) break;
        red[tid] = acc[i];
        __syncthreads();
        for (int s = TPB / 2; s > 0; s >>= 1) {
            if (tid < s) red[tid] += red[tid + s];
            __syncthreads();
        }
        if (tid == 0) atomicAdd(dw + c * K + k, red[0]);
        __syncthreads();
    }
}

// ---------------- host wrappers ----------------

torch::Tensor dwconv_fwd(torch::Tensor x, torch::Tensor w, c10::optional<torch::Tensor> bias,
                         int64_t dil) {
    TORCH_CHECK(x.is_contiguous() && w.is_contiguous(), "x/w must be contiguous [B,C,T]/[C,1,K]");
    const int B = x.size(0), C = x.size(1), T = x.size(2), K = w.size(2);
    auto y = torch::empty_like(x);
    const int halo = (K / 2) * (int)dil;
    const int tile_len = TPB * ILP + 2 * halo;
    dim3 grid((T + TPB * ILP - 1) / (TPB * ILP), B, C);
    dim3 block(TPB);
    size_t smem = (tile_len + 64) * sizeof(float);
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
    const int tile_len = TPB * ILP + 2 * halo;
    dim3 grid((T + TPB * ILP - 1) / (TPB * ILP), B, C);
    dim3 block(TPB);
    size_t smem = (tile_len + 64) * sizeof(float);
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
    dim3 grid(((int)K + TPAR - 1) / TPAR, 1, C);
    dim3 block(TPB);
    size_t smem = 0;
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

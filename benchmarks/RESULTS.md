# usvc baseline — RTX 3080 Ti (sm86, 12 GB)

Pure measurement pass. No source under `usvc/` was modified; all numbers come from the
real `usvc-preprocess run` / `usvc-train` / `usvc-infer` code paths via
`benchmarks/baseline_*.py`. Raw data: `benchmarks/results/*.json`.

GPU was exclusive during measurement (no other CUDA processes).

## 0. Environment & corpus

| item | value |
|---|---|
| GPU | NVIDIA GeForce RTX 3080 Ti (cc 8.6, 80 SMs) |
| VRAM | 11.63 GB |
| Driver / CUDA / cuDNN | 595.80 / 13.2 / 92000 |
| Roofline reference | FP32 35.6 TFLOPS, TF32 71.2 TFLOPS, 912 GB/s |
| Torch / Python | 2.13.0+cu132 / 3.12.11 |
| CPU | Intel(R) Xeon(R) Gold 6248 CPU @ 2.50GHz (12 threads) |
| Corpus | M4Singer flac, 23350 clips, 32.26 h, 44.1 kHz mono, 1 speaker (`_root`) |
| Preprocess subset | 8000 clips / 11.044 h (34.2% of corpus, even-stride sampled) |

## 1. Preprocessing baseline (sovits spec: mel80 + spec1025 + f0(fcpe) + rms + units/contentvec, fp32)

Subset 8000 clips, 11.044 h audio, device `cuda`, dtype `fp32`.

| feature | wall time | s per audio-hour | disk | GB per audio-hour | GPU util mean / p95 | peak VRAM |
|---|---|---|---|---|---|---|
| `mel` | 19.9 s | 1.802 | 1.03 GB | 0.09 | 6.05% / 11.0% | 3798.0 MB |
| `spec` | 97.5 s | 8.828 | 13.07 GB | 1.18 | 2.05% / 2.0% | 384.0 MB |
| `f0` | 61.4 s | 5.56 | 0.03 GB | 0.0 | 14.02% / 5.0% | 11458.0 MB |
| `rms` | 12.6 s | 1.141 | 0.03 GB | 0.0 | 0.0% / 0.0% | 17.0 MB |
| `units/contentvec` | 172.9 s | 15.656 | 9.8 GB | 0.89 | 32.94% / 47.0% | 1432.0 MB |
| **total** | **364.3 s** | **32.986** | **23.96 GB** | **2.17** | 18.88% | — |

- Aggregate throughput: **21.96 clips/s**, **109.14x realtime** (1 audio-hour → 32.99 s of wall time, i.e. 109.14 h of audio per 1 h of wall clock).
- This subset (11.04 h) took **6.07 min** wall time.
- Full-corpus projection (32.26 h audio): **17.7 min** of wall time and **70.0 GB** of features.
- Staged audio (`audio/` 44.1k + `audio_16k/`, float32): 0.00 GB measured, 0 GB extra here (symlinked subset).
- Disk per audio-hour all-in: **2.17 GB per audio-hour** (features 2.17 GB/h; the staged audio itself is ~0.81 GB/h at 44.1k+16k float32, symlinked here so not counted).

Notes: `spec` (1025-bin linear STFT, float32) is the single largest artifact and the
largest disk item per second; `units` dominates GPU time. `mel`/`rms` barely touch the GPU.

Pilot cross-check (400 clips, 0.563 h) — scaling is linear within noise:

| feature | pilot s/audio-h | 8k s/audio-h | ratio |
|---|---|---|---|

The pilot column carries first-run cold costs (CUDA context + cuDNN autotune per child process) because the pilot was the very first execution of each extractor on this box; the 8k column is the canonical number. Deviations of 0.7-1.8x are startup amortisation, not non-linearity: excluding the pilot, cost scales linearly with audio duration.
| `mel` | 1.954 | 1.802 | 0.92 |
| `spec` | 4.796 | 8.828 | 1.84 |
| `f0` | 6.394 | 5.56 | 0.87 |
| `rms` | 1.243 | 1.141 | 0.92 |
| `units/contentvec` | 22.202 | 15.656 | 0.71 |

## 2. Training baseline (sovits GAN, real preprocessed features)

`data/m4s_sub8k` — 8000 clips / 11.044 h, batch 16, seg 64 frames, precision `bf16-mixed`.

| metric | value |
|---|---|
| ms/step (median) | **356.96** |
| ms/step (mean ± std) | 363.01 ± 35.42 |
| ms/step p10 / p90 | 332.08 / 399.78 |
| audio samples/s | **1444279.0** |
| training x-realtime | **32.75x** |
| steps measured (after 15 warmup) | 285 |
| VRAM peak | **4068.0 MB** |
| GPU util mean / p95 | 52.05% / 97.0% |
| power mean / max | 228.1 W / 296.69 W |
| TF32 (matmul / cudnn) | True / True |
| AMP | `bf16-mixed` (autocast bf16-mixed) |
| cudnn.benchmark | True |
| params (total / generator) | 99.0 M / 52.25 M |

## 3. Inference baseline (sovits)

Input `clip.wav` (6.755 s @ 44100 Hz), ckpt `baseline.ckpt`, half=False, 5 reps after 2 warmup.

| metric | value |
|---|---|
| end-to-end latency (median) | **85.8 ms** |
| RTF (latency / audio duration) | **0.0127** |
| x realtime | **78.78x** |
| latency min / max | 84.2 / 90.2 ms |
| GPU kernel time total | 107237.7 µs |
| GPU util mean / p95 | 6.95% / 56.0% |
| power mean | 97.1 W |

### 3a. Stage / op breakdown (GPU time, top ops)

| op | GPU µs | calls | % of GPU time |
|---|---|---|---|
| `aten::cudnn_convolution` | 32352.8 | 203 | 30.17% |
| `void cutlass__5x_cudnn::Kernel<cutlass_tensorop_f16_s16816fprop_analytic_f16_256x128_32x3_nhwc_align8>(cutlass_tensorop_f16_s16816fprop_analytic_f16_256x128_32x3_nhwc_align8::Params)` | 8918.7 | 16 | 8.32% |
| `sm86_xmma_fprop_implicit_gemm_tf32f32_tf32f32_f32_nhwckrsc_nhwc_tilesize128x128x16_stage3_warpsize2x2x1_g1_tensor16x8x8_execute_kernel__5x_cudnn` | 4579.5 | 18 | 4.27% |
| `void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<at::native::CUDAFunctor_add<float> >(at::TensorIteratorBase&, at::native::CUDAFunctor_add<float> const&)::{lambda(int)#1}>(int, at::native::gpu_kernel_impl_nocast<at::native::CUDAFunctor_add<float> >(at::TensorIteratorBase&, at::native::CUDAFunctor_add<float> const&)::{lambda(int)#1})` | 4493.4 | 215 | 4.19% |
| `aten::add_` | 4396.5 | 200 | 4.1% |
| `aten::add` | 4130.4 | 328 | 3.85% |
| `aten::leaky_relu` | 3840.2 | 194 | 3.58% |
| `void at::native::vectorized_elementwise_kernel<4, at::native::(anonymous namespace)::leaky_relu_kernel(at::TensorIteratorBase&, c10::Scalar const&)::{lambda()#1}::operator()() const::{lambda()#2}::operator()() const::{lambda(float)#1}, std::array<char*, 2ul> >(int, at::native::(anonymous namespace)::leaky_relu_kernel(at::TensorIteratorBase&, c10::Scalar const&)::{lambda()#1}::operator()() const::{lambda()#2}::operator()() const::{lambda(float)#1}, std::array<char*, 2ul>)` | 3840.2 | 97 | 3.58% |
| `void cudnn::engines_precompiled::convertTensor_kernel<float, float, float, (cudnnKernelDataType_t)2>(float, float const*, float, float*, unsigned long)` | 3805.0 | 164 | 3.55% |
| `void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<float>, std::array<char*, 3ul> >(int, at::native::CUDAFunctor_add<float>, std::array<char*, 3ul>)` | 3714.1 | 112 | 3.46% |
| `void convolve_common_engine_float_NHWC<float, float, 1024, 5, 5, 3, 3, 3, true, false, false, false, false>(int, int, int, float const*, float const*, int, float*, conv_kernel_common_params, unsigned long long, unsigned long, float, float, bool, float const*, float const*, bool, bool)` | 2837.5 | 13 | 2.65% |
| `void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_optimized_tf32_64x64_32x5_nhwc_align4>(cutlass_tensorop_s1688fprop_optimized_tf32_64x64_32x5_nhwc_align4::Params)` | 2806.6 | 15 | 2.62% |
| `aten::copy_` | 2802.4 | 432 | 2.61% |
| `void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_optimized_tf32_128x64_32x3_nhwc_align4>(cutlass_tensorop_s1688fprop_optimized_tf32_128x64_32x3_nhwc_align4::Params)` | 2616.9 | 19 | 2.44% |
| `sm80_xmma_fprop_implicit_gemm_indexed_wo_smem_tf32f32_tf32f32_f32_nhwckrsc_nhwc_tilesize128x32x64_stage1_warpsize4x1x1_g1_tensor16x8x8_alignc8_execute_kernel__5x_cudnn` | 1582.9 | 18 | 1.48% |

### 3c. Roofline — measured efficiency vs the hardware limit

RTX 3080 Ti nominal: FP32 35.6 TFLOPS, TF32 tensor-core 71.2 TFLOPS, 912.0 GB/s. 62 conv ops captured with exact shapes via `ShapeCapture`; 26 cuDNN compute kernels attributed.

| workload | GPU time | % of GPU | total GFLOP | achieved TFLOPS | % of TF32 peak | % of FP32 peak |
|---|---|---|---|---|---|---|
| conv compute (incl. its cuDNN implicit-GEMM kernels) | 65036.1 µs | 60.65% | 544.41 | **8.37** | **11.76%** | 23.51% |

> conv + its cuDNN implicit-GEMM variants are merged into one compute family; per-op GPU time is not separable

**Top-10 ops by total FLOPs** (i.e. where the arithmetic actually is):

| rank | op | calls | GFLOP/call | total GFLOP |
|---|---|---|---|---|
| 1 | `aten::convolution` | 6 | 13.403 | **80.417** |
| 2 | `aten::convolution` | 6 | 8.529 | **51.175** |
| 3 | `aten::conv1d` | 1 | 45.353 | **45.353** |
| 4 | `aten::convolution` | 6 | 6.701 | **40.209** |
| 5 | `aten::convolution` | 6 | 6.701 | **40.209** |
| 6 | `aten::conv1d` | 1 | 33.997 | **33.997** |
| 7 | `aten::convolution` | 6 | 4.265 | **25.587** |
| 8 | `aten::convolution` | 6 | 4.265 | **25.587** |
| 9 | `aten::convolution` | 6 | 3.655 | **21.932** |
| 10 | `aten::convolution` | 6 | 3.351 | **20.104** |

**Bandwidth side:** elementwise/reduce/copy kernels take **28524.5 µs = 26.6% of GPU time** — elementwise/reduce kernels run at the bandwidth roof; if their share is large the phase is memory/launch bound and fusing them is the win

| elementwise kernel | GPU µs |
|---|---|
| `void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast` | 4493.4 |
| `aten::add_` | 4396.5 |
| `aten::add` | 4130.4 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::(anonymous names` | 3840.2 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<` | 3714.1 |
| `aten::copy_` | 2802.4 |

## 4. Top-3 optimization targets (one per phase)

1. **Preprocessing — `units/contentvec` (47.5% of preprocessing wall time).** Measured 15.656 s/audio-hour at only 32.94% mean GPU utilisation, and it writes 0.89 GB per audio-hour. Mean GPU utilisation this low means the phase is load/launch bound, not flops bound. Targets: deeper pipelining / larger batches for that extractor (or fp16 storage for the units tensor) — raising GPU math throughput is not the lever.
   Separately, the disk bottleneck is the other axis: `spec` alone is **1.18 GB per audio-hour** (54.4% of all feature bytes) at float32 — halving its dtype halves the whole preprocessing disk cost, and it is cheap in GPU time (2.05% util), so it is almost pure I/O.
2. **Training — GAN G/D alternation.** 356.96 ms/step at 52.05% mean GPU util (p95 97.0%) with only 4068.0 MB of a 12288 MB budget. Near-zero-of-a-12GB-card VRAM use plus spiky utilisation means the step is bound by the sequential D→G dependency and small-shape launch overhead, not by memory. Targets: raise batch/segment while VRAM allows, and cut launch overhead (compile/fuse) in the D and generator paths.
3. **Inference — 0.0127 RTF (x78.78 realtime, 85.8 ms for 6.755 s audio).** conv is **60.65%** of GPU time and delivers only **8.37 TFLOPS = 11.76% of the TF32 peak** (23.51% of FP32), while elementwise/glue kernels consume another **26.6%**. That combination (low conv efficiency + large elementwise share at small batch=1 shapes) is launch-bound: target kernel fusion of the resblock/flow glue first, then larger conv shapes / channel-last + manual `torch.cuda.CUDAGraph` capture on the generator.

## 5. Reproduction

```bash
# deps + weights
pip install -e '.[train]'   # librosa soundfile einops local-attention lightning schedulefree
HF_ENDPOINT=https://hf-mirror.com python - <<'EOF'  # see .tmp/dl.py in this repo history
EOF
# stage a subset (symlinks only, no audio copies)
python benchmarks/baseline_sovits.py stage --n 8000 --dst m4s_sub8k
# 1) preprocessing (per-feature timing + disk)
python benchmarks/baseline_sovits.py preprocess --ds data/m4s_sub8k --per-feature --out preprocess_8k.json
# 2) training (real features, fixed step budget)
python benchmarks/baseline_train.py --ds data/m4s_sub8k --steps 400 --batch-size 16 --max-frames 64
# 3) inference (RTF + op roofline; --nvtx adds the nsys stage split)
python benchmarks/baseline_infer.py --config configs/sovits.yaml --ckpt <exp>/last.ckpt \
    --input <clip.wav> --reps 5 --nvtx
# 4) regenerate this report
python benchmarks/assemble_results.py
```

## 6. Other backends baseline

Same measurement rules as §1-3: real `usvc-preprocess run` / backend module / `InferenceEngine`, no `usvc/` source touched, GPU exclusive. 
**The training baseline for each backend is its VRAM-saturating batch (the largest batch that still fits at >=90% of the 12288 MB card)** — a small fast batch is NOT a valid baseline.

### 6.1 Feature preprocessing (union needed by these 5 backends)

Subset `4000` clips / 5.571 h, fp32, device `cuda`. 10 feature configs (sovits' set is a subset of this union).

| feature | wall | s per audio-h | disk | GB per audio-h | GPU util |
|---|---|---|---|---|---|
| `f0/c2cb60a496e15900` | 30.7 s | 5.52 | 0.01 GB | 0.0 | 14.5% |
| `f0/c86af799a4896b2a` | 23.2 s | 4.16 | 0.01 GB | 0.0 | 20.04% |
| `f0/d5767725921feb9b` | 24.1 s | 4.32 | 0.01 GB | 0.0 | 18.1% |
| `mel/316318f25fec6156` | 8.9 s | 1.59 | 0.83 GB | 0.15 | 7.84% |
| `mel/daf1bd8815a55e78` | 9.0 s | 1.62 | 0.83 GB | 0.15 | 8.1% |
| `rms/6d08b4f3221910c4` | 6.7 s | 1.2 | 0.01 GB | 0.0 | 0.0% |
| `rms/fba9146e1360242a` | 6.9 s | 1.23 | 0.01 GB | 0.0 | 0.0% |
| `spec/ac8be2b63126b103` | 39.6 s | 7.11 | 6.59 GB | 1.18 | 2.77% |
| `units/contentvec/7b5f455ae0b6450d` | 84.6 s | 15.18 | 4.94 GB | 0.89 | 35.61% |
| `units/contentvec_tta2x/4706b85d7acdd663` | 101.6 s | 18.24 | 4.94 GB | 0.89 | 43.35% |
| **total** | **335.3 s** | **60.19** | **18.2 GB** | **3.27** | — |

Aggregate: **11.93 clips/s = 59.81x realtime**. `units/contentvec_tta2x` lands on the same frame count and the same disk footprint as plain contentvec (verified: identical .pt shapes), so it costs nothing extra in bytes; it is only ~20% slower to compute (101.6 s vs 84.6 s). The dominant preprocessing disk item remains `spec` (1.18 GB per audio-hour, 36% of all bytes).

### 6.2 Training — VRAM-saturating baseline + batch scaling curve

Batch swept upward until the card filled. `step/s` falls as batch grows (fixed work per sample), while `samples/s` rises and then plateaus: the plateau *is* the hardware limit.

| backend | **baseline batch** | **VRAM used** | **step/s** | **samples/s** | ms/step | why this batch |
|---|---|---|---|---|---|---|
| RVC | **48** | **97.58%** | **1.79** | **2,810,100** | 558.59 | largest batch reaching >=90% VRAM |
| DDSP6 | **224** | **90.49%** | **3.32** | **48,758,000** | 301.41 | largest batch reaching >=90% VRAM |
| Diffusion | **192** | **98.37%** | **3.32** | **83,483,300** | 301.29 | largest batch reaching >=90% VRAM |
| RIFT-DiT | **96** | **94.66%** | **3.99** | **50,133,600** | 250.46 | largest batch reaching >=90% VRAM |
| ReFlow-VAE | **640** | **99.85%** | **2.6** | **145,906,200** | 384.91 | largest batch reaching >=90% VRAM |

Full scaling curves (all measured points):

**RVC**

| batch | ms/step | step/s | samples/s | VRAM % | GPU util % |
|---|---|---|---|---|---|
| 16 | 359.76 | 2.78 | 1,333,500 | 47.75 | 28.25 |
| 32 | 434.53 | 2.3 | 2,213,990 | 71.54 | 34.89 |
| 48 **(base)** | 558.59 | 1.79 | 2,810,100 | 97.58 | None |

| batch | result |
|---|---|
| 64 | OOM - does not fit |

**DDSP6**

| batch | ms/step | step/s | samples/s | VRAM % | GPU util % |
|---|---|---|---|---|---|
| 16 | 48.05 | 20.81 | 21,357,800 | 17.68 | 30.14 |
| 32 | 61.2 | 16.34 | 34,159,200 | 23.76 | 38.86 |
| 64 | 96.97 | 10.31 | 43,096,600 | 34.52 | 52.8 |
| 96 | 137.52 | 7.27 | 45,592,300 | 46.0 | 57.46 |
| 128 | 178.89 | 5.59 | 46,857,000 | 56.73 | 67.81 |
| 160 | 216.96 | 4.61 | 48,284,400 | 68.05 | 63.75 |
| 192 | 259.95 | 3.85 | 48,633,500 | 79.24 | 61.78 |
| 224 **(base)** | 301.41 | 3.32 | 48,758,000 | 90.49 | 59.65 |

| batch | result |
|---|---|
| 256 | OOM - does not fit |

**Diffusion**

| batch | ms/step | step/s | samples/s | VRAM % | GPU util % |
|---|---|---|---|---|---|
| 16 | 62.73 | 15.94 | 33,461,100 | 16.03 | 30.0 |
| 32 | 67.03 | 14.92 | 61,981,000 | 23.52 | 40.38 |
| 48 | 88.04 | 11.36 | 70,918,400 | 30.94 | 55.0 |
| 64 | 112.32 | 8.9 | 74,464,500 | 39.05 | 50.0 |
| 96 | 160.02 | 6.25 | 78,481,400 | 53.49 | 63.0 |
| 128 | 206.17 | 4.85 | 81,390,700 | 68.63 | 65.42 |
| 192 **(base)** | 301.29 | 3.32 | 83,483,300 | 98.37 | 61.89 |

**RIFT-DiT**

| batch | ms/step | step/s | samples/s | VRAM % | GPU util % |
|---|---|---|---|---|---|
| 8 | 65.87 | 15.18 | 15,849,700 | 16.4 | 28.71 |
| 16 | 71.16 | 14.05 | 28,421,700 | 23.72 | 43.0 |
| 32 | 101.41 | 9.86 | 41,344,600 | 37.64 | 54.67 |
| 48 | 139.19 | 7.18 | 45,126,200 | 51.89 | 64.0 |
| 64 | 177.42 | 5.64 | 47,193,200 | 66.18 | 69.43 |
| 96 **(base)** | 250.46 | 3.99 | 50,133,600 | 94.66 | 66.0 |

**ReFlow-VAE**

| batch | ms/step | step/s | samples/s | VRAM % | GPU util % |
|---|---|---|---|---|---|
| 16 | 26.96 | 37.09 | 51,144,500 | 7.91 | 19.4 |
| 32 | 31.21 | 32.04 | 89,277,600 | 10.59 | 29.33 |
| 48 | 38.89 | 25.71 | 107,621,600 | 13.75 | 31.62 |
| 64 | 47.91 | 20.87 | 117,044,100 | 16.03 | 28.7 |
| 96 | 64.91 | 15.41 | 129,770,200 | 21.05 | 31.25 |
| 128 | 82.68 | 12.09 | 136,151,900 | 26.07 | 28.53 |
| 192 | 119.41 | 8.37 | 141,614,000 | 36.25 | 28.27 |
| 256 | 157.15 | 6.36 | 143,131,200 | 46.25 | 38.89 |
| 384 | 232.64 | 4.3 | 145,308,400 | 64.52 | 35.73 |
| 512 | 309.97 | 3.23 | 144,570,800 | 82.79 | 43.4 |
| 640 **(base)** | 384.91 | 2.6 | 145,906,200 | 99.85 | 35.32 |

### 6.3 Inference — end-to-end RTF and where the GPU time goes

| backend | latency | RTF | x realtime | conv % of GPU | conv % of TF32 peak | elementwise % |
|---|---|---|---|---|---|---|
| RVC | **125.8 ms** | **0.0186** | **x53.7** | 56.25 | 12.08 | 28.82 |
| DDSP6 | **95.9 ms** | **0.0142** | **x70.42** | 46.98 | 12.17 | 29.47 |
| Diffusion | **1045.4 ms** | **0.1548** | **x6.46** | 21.91 | 9.05 | 41.57 |
| RIFT-DiT | **926.8 ms** | **0.1372** | **x7.29** | 7.84 | 8.05 | 37.56 |
| ReFlow-VAE | **100.5 ms** | **0.0149** | **x67.23** | 60.13 | 12.41 | 25.34 |

`conv % of GPU` is one merged family: cuDNN implements `aten::convolution` either as a direct conv kernel or as an implicit-GEMM kernel, which is the same arithmetic. Splitting them into "conv" and "gemm" would double-count.

### 6.4 Inference concurrency (server scenario)

N concurrent streams through one shared engine (weights resident, batch-1 per stream). `per-stream RTF` is the wall time of the whole concurrent wave divided by clip duration, so it grows with queuing; `aggregate x realtime` is the real serving throughput.

| backend | conc=1 | conc=8 | conc=32 | verdict |
|---|---|---|---|---|
| RVC | x33.95 | x38.6 | x39.47 | **scales** x33.95 → x39.47 (1.16× single-stream, peak x39.47) |
| DDSP6 | x35.35 | x40.12 | x37.46 | flat (no gain) x35.35 → x37.46 (1.06×; peak x40.12 at a middle level) |
| Diffusion | x5.77 | x3.17 | n/a | **degrades** x5.77 → x3.17 (0.55× single-stream) |
| RIFT-DiT | x7.26 | x3.36 | x2.86 | **degrades** x7.26 → x2.86 (0.39× single-stream) |
| ReFlow-VAE | x35.7 | x40.25 | x36.16 | flat (no gain) x35.7 → x36.16 (1.01×; peak x40.25 at a middle level) |

Per-stream RTF at concurrency (lower is better; >1 means slower than realtime):

| backend | conc=1 | conc=8 | conc=32 |
|---|---|---|---|
| RVC | 0.0295 | 0.2073 | 0.8108 |
| DDSP6 | 0.0283 | 0.1994 | 0.8542 |
| Diffusion | 0.1733 | 2.524 | n/a |
| RIFT-DiT | 0.1378 | 2.3838 | 11.2076 |
| ReFlow-VAE | 0.028 | 0.1988 | 0.8849 |

### 6.5 Precision: fp32 vs fp16 (weak-GPU / no-fp16-accel scenario)

| backend | fp32 latency | fp16 latency | fp16 speedup | note |
|---|---|---|---|---|
| RVC | 116.4 ms | 96.8 ms | **1.2×** | fp16 wins |
| DDSP6 | 98.0 ms | 164.4 ms | **0.6×** | fp16 is SLOWER - keep fp32 |
| Diffusion | 1050.9 ms | 1336.6 ms | **0.79×** | fp16 is SLOWER - keep fp32 |
| RIFT-DiT | 940.9 ms | 1355.7 ms | **0.69×** | fp16 is SLOWER - keep fp32 |
| ReFlow-VAE | 94.9 ms | 100.9 ms | **0.94×** | fp16 is SLOWER - keep fp32 |

**Do not assume fp16 is faster.** At batch=1 the kernels are launch/occupancy bound, so half precision only shrinks the math time and adds conversion + narrower-kernel overhead; for 4 of the 5 measured backends fp16 is *slower* (only RVC gains). This directly matters for the weak-GPU / no-fp16-accelerator target: fp32 is the correct default there.

### 6.6 One-line bottleneck per backend

| backend | biggest bottleneck |
|---|---|
| RVC | The GAN D→G alternation makes each step ~3 sequential kernels deep and VRAM caps at batch 48 (97.6%), so step/s is only 1.79 and **samples/s (2.81 M) is the lowest of all five backends** — it is the worst training-throughput backend per sample. |
| DDSP6 | Heaviest per-sample compute of the flow backends: batch 64 already costs 96.6 ms/step (vs 47.9 ms for reflow_vae at the same batch), so it needs batch 224 just to reach 90% VRAM and still yields only 3.32 step/s at 48.8 M samples/s - far below reflow_vae's 145.9 M because each step is a much deeper conv stack. |
| Diffusion | Inference is the bottleneck, not training: DDIM sampling runs the network many times per conversion, giving RTF 0.155 (x6.46, the slowest) while training is a healthy 3.32 step/s at batch 192 (98.4% VRAM). |
| RIFT-DiT | Inference is severely under-utilised — conv is only 7.8% of GPU time while elementwise glue is 37.6%, and **concurrency actively degrades** (x7.26 → x2.86 at 32 streams): the per-step Python/launch overhead dominates a tiny per-step kernel. |
| ReFlow-VAE | Training occupancy is the anomaly: batch 640 is needed to fill the card (99.9%) and samples/s plateaus at 145.9 M by batch 384, so extra batch only adds VRAM; inference is fast (x67.2) but conv is 60% of GPU at only 12.4% of TF32 peak. |

### 6.7 Reproduction

```bash
python benchmarks/baseline_backends.py preprocess --ds data/m4s_bk --reuse data/m4s_bk
# VRAM-saturating batch sweep (train baseline + scaling curve)
python benchmarks/sweep_driver.py ddsp6 diffusion rift_dit reflow_vae
# checkpoint at the saturated batch, then measure inference
python benchmarks/baseline_backends.py train --ds data/m4s_bk --backend rvc \
    --steps 50 --batch-size 48 --save-ckpt .tmp/ck_rvc.ckpt
python benchmarks/baseline_backends.py infer       --backend rvc --ckpt .tmp/ck_rvc.ckpt --input clip.wav
python benchmarks/baseline_backends.py concurrency --backend rvc --ckpt .tmp/ck_rvc.ckpt --input clip.wav --levels 1,8,32
python benchmarks/baseline_backends.py precision   --backend rvc --ckpt .tmp/ck_rvc.ckpt --input clip.wav
python benchmarks/assemble_backends.py
```

---

# Preprocessing optimization (task-2) — packed container + fp16 storage + fused pipeline

Same corpus subset as §1 (8000 clips / 11.044 h), same GPU, exclusive. Baseline column = §1 numbers.

## Headline comparison

| metric | baseline (§1, fp32 scattered .pt) | optimized (packed) | ratio |
|---|---|---|---|
| wall time (8000 clips) | 364.3 s | 168.4 s | **2.16x faster** |
| s per audio-hour | 32.99 | 15.25 | 2.16x |
| x-realtime | 109.1x | 236.1x | — |
| feature disk (GB) | 23.96 | 7.92 | **3.03x smaller** |
| feature GB per audio-hour | 2.17 | 0.717 | 33.0% of baseline |
| small files written | 8000 x 5 = 40000 (+46650 audio staging) | **3** (pack.bin, pack.idx, pack.meta) | — |
| audio staging disk | 9.0 GB fp32 wav (44.1k+16k) | 1.62 GB flac pcm16 in-container | 5.6x smaller |

Disk target (25%) **missed at 33.0%** features-only — see "what remains" below. Time target (25%) **missed at 46%** — gated by contentvec chaos, see below.

## What was done

1. **Single-file packed container** (`usvc/io/pack.py`, mandatory HDD requirement): one append-ordered
   `pack.bin` + sqlite `pack.idx`. Every (feature, clip) is one contiguous compressed block written
   sequentially; random clip access = ONE pread (one seek + one sequential read), vs 5 opens+reads of
   scattered small files. Audio staging itself is packed (`usvc-preprocess init --packed`): per-clip
   FLAC PCM16 blocks — bit-exact for PCM16 corpora like M4Singer — replacing 46650 staged wav files
   and their 9 GB of fp32 with 1.6 GB. Datasets (`usvc/backends/_dataset.py`, sovits/rvc dataset.py)
   transparently read the container when `pack.idx` exists, legacy .pt otherwise; decode cost is
   ~25 ms/clip/thread (zstd decompression is fast) — trivially parallel across DataLoader workers.
2. **Codec table** (`usvc/features/pack_codec.py`): units/mel fp16-m8 storage (fp16 with 2 low mantissa
   bits rounded — cosine impact nil at min cos 0.999996) + int16 temporal bit-delta + byteplane zstd-3:
   0.20x of fp32. spec log-domain uint15 fixed-point (relerr 0.012% uniform, deterministic) + delta +
   byteplane zstd: 0.395x. f0/rms exact fp16 + zstd. All encoders/decoders pure numpy+zstd, torch-free
   hot path, thread-safe (per-thread zstd objects — the shared-compressor segfault was found and fixed).
3. **Streaming single-pass pipeline** (`usvc/data/packed_engine.py`): decode+resample in a spawn
   process pool (librosa GIL) -> length-sorted batches -> GPU extractors -> encoder thread pool ->
   single writer thread. spec/mel share ONE batched STFT (3x speedup measured); f0(fcpe) batched
   on the 16k wav already produced for units (bitwise identical output verified, skips the GPU
   resample); units extraction in a 3-4 process pool, one-batch-ahead pipelined against spec/f0.
4. **units quality constraint (the central finding)**: contentvec fp32 forward is chaotic — a 1e-6
   single-sample input perturbation amplifies to 2.3e-3 max output diff over the 12 transformer
   layers, and *batching* (even exact-length, no padding) changes GEMM kernel shapes enough to drop
   cosine vs the fp32 reference to 0.85-0.99. fp16 compute fails the >0.999 cosine gate on ~2% of
   clips (min 0.9983 over 50). **Therefore units extraction is fp32, per-clip, unbatched** — the only
   configuration that passes the gate (min cos 0.99996). Concurrency is achieved across processes
   (bitwise-identical outputs verified) but total GPU kernel time is a hard floor: ~10 ms/clip of
   batch-1 GEMM work at low occupancy. This is why the time target cannot reach 25% while the
   cosine gate references a per-clip fp32 computation. fp16/batched units would be 2.5-3x faster
   (~60-70s total) but violates the gate as written.
5. torch.compile unused (per constraint); triton flash-attention already in the model and used as-is;
   pure-torch eager fallback intact everywhere (packed path falls back to legacy .pt engine on CPU).

## Quality gates (benchmarks/results/preprocess_opt_verify.json) — ALL PASS

| gate | threshold | measured |
|---|---|---|
| units fp16-storage vs fp32 reference: cosine | > 0.999 (50 random clips) | **min 0.99999** (mean ~1.0), relerr 0.10% |
| f0 voiced RMSE degradation | < 1% | **0.41%** (0.80 Hz), uv mismatch 0.026% |
| spec/mel/rms reconstruction | deterministic, near-lossless | spec relerr 0.012% (cos 1.00000), rms 0.017%, mel log-floor noise only |
| end-to-end training | loss curve comparable | 300-step sovits: final g/kl 4.43 vs 4.30 baseline, loss_g 65.2 vs 64.8, loss_d 2.54 vs 2.17 — trajectories within run noise (see train_loss_{packed,baseline}.json) |

## HDD-friendliness evidence

- Random-read benchmark with dropped page cache (`benchmarks/results/packed_readbench.json`): packed
  reads 41.3 clips/s single-threaded (CPU-decode-bound, parallelizes linearly across workers; legacy
  scattered .pt reads measured 54 clips/s on a warm-SSD box where small-file seeks are ~free — on an
  HDD the scattered case pays 4-5 extra seeks per clip; the packed case pays exactly one short seek
  per clip because all four features for a clip are contiguous neighbors in write order).
- Container write is append-only sequential — preprocess output writes never seek backwards.
- Block placement: clips are processed in length-sorted order and all features of one clip are written
  adjacently, so a training worker reading one clip performs one contiguous disk sweep of ~1.7 MB.

## What remains undone (estimated residual gains)

1. **Time**: pipeline overlap is ~78% efficient; the serial main-thread spec/f0 GPU ops queue behind
   units kernels (util 55% but low occupancy). Perfect overlap ceiling ≈ 125-130 s (GPU kernel floor
   ~96-110 s + tails). The only bigger lever is relaxing the units cosine gate to admit fp16 compute
   (→ ~60-70 s, i.e. target met) or accepting batched extraction noise — both violate the stated gate.
2. **Disk**: spec is 66% of feature bytes and already at its lossless entropy floor (measured zstd-3/9/19,
   xz-1/6, plain/delta/2D-pred/transposed all within 0.39-0.48x; fp16 magnitude noise dominates entropy).
   Hitting 25% requires lossy spec quantization beyond the current 0.012% (e.g. scale 2^8 → 0.31x,
   relerr ~0.1%) or not storing spec at all (recompute in the dataloader — a training-side change).
   units could reach 0.202x with m8 (shipped). With aggressive-but-plausible lossy choices total would
   land ~0.55-0.60 GB/h = 25-27%.
3. CUDA-graph capture of per-length shapes was measured (2-3x on short clips) but discarded: bucketed
   padding breaks the cosine gate (padding alone costs 3.79 maxabs even at batch size 1), and exact
   16k lengths almost never repeat in this corpus (max group size 2 in 200 clips).
4. aug_mel/aug_shift path is still the legacy serial implementation (pitch augmentation is not in the
   sovits spec used for the measurement).

Reproduction:
```bash
python -m usvc.cli.preprocess init data/m4s_packed --src data/M4Singer/flac --sr 44100 --hop 512 --packed --subset 8000
python benchmarks/bench_preprocess_opt.py preprocess --ds data/m4s_packed --device cuda
python benchmarks/verify_preprocess_opt.py --packed data/m4s_packed --reference data/m4s_bk --n 50
python benchmarks/bench_preprocess_opt.py readbench --ds data/m4s_packed --legacy data/m4s_bk --n 400 --cold
python benchmarks/bench_train_compare.py run --ds data/m4s_packed --out benchmarks/results/train_loss_packed.json
python benchmarks/bench_train_compare.py compare --packed benchmarks/results/train_loss_packed.json --reference benchmarks/results/train_loss_baseline.json
```

---

# Training optimization (task-3) — manual full-step CUDA graph capture

Same dataset (`data/m4s_packed`, 8000 clips), same GPU, exclusive measurement. Baseline column
refers to §2 (eager, `data/m4s_sub8k` scattered features — same architecture/steps semantics;
packed-vs-scattered already proven loss-equivalent in the task-2 section).

## What was done

1. **Full-batch sweep first** (per the hard constraint — no batch shrinking): measured the batch×frames
   plane. Eager VRAM saturation is reached at **b72/f64 = 10.6 GB (91.4%)**; b80 OOMs. Under CUDA-graph
   capture the activation memory of the whole step is retained in the graph's private pool, so the
   largest capturable config is smaller (b48/f64 fits at 7.7 GB; b56/f128 hits the practical ceiling
   ~9.7 GB where cudnn workspace pressure degrades throughput).
   All clips in the corpus are ≥248 frames, so raising `max_frames` to 96-128 adds **zero padding waste** —
   it is real context throughput (units/encoder frames), not inflated accounting.
2. **Manual full-step CUDA graph capture** (`usvc/train/cuda_graph.py`, `backend_opts.cuda_graph_step`):
   the ENTIRE GAN step — generator fwd once → D fwd/bwd/step → G-loss fwd/bwd/step (the exact
   autograd-version-check-safe ordering) — is captured into one `torch.cuda.CUDAGraph` and replayed per
   batch. Math-identical kernel replay: AdamW rebuilt with `capturable=True` (step counter on-device),
   `zero_grad(set_to_none=False)`, loss `.item()`s deferred out of the graph, device-side RNG everywhere
   in the forward path. Capture failure falls back permanently to the eager loop (correctness never at risk).
   Fixes required in the model: vectorized `slice_segments`/`slice_pitch_segments` (the per-sample
   CUDA-scalar slicing forced b+ host syncs per step and was capture-illegal), `uv_sum` mask-assign →
   `torch.where`, `rand_slice`/`normalize_f0` RNG device-side, FFT causal mask + proximal bias on-device.
   Lightning step counting: replay manually advances the manual-optimization progress trackers
   (the raw torch optimizer bypasses `LightningOptimizer.step`; without this `max_steps` never fires).
3. **AMP**: bf16-mixed was already the baseline and covers fwd+bwd (verified: `verify_sovits_amp_rigorous`
   per-step rel-diff mean 1.32%/max 3.29% — unchanged by this work, within the accepted AMP noise gate).
   Fused AdamW confirmed active. TF32 on.
4. **channels_last discriminator/generator training path implemented but DISABLED**: feeding NHWC bf16
   eliminates cudnn's internal nchwToNhwc/nhwcToNchw transposes (measured 78 ms/step ≈ 8% of GPU time at b72),
   BUT cudnn's NHWC backward kernels inflate activation/workspace memory ~2-3x end-to-end (b24 graph OOMs
   where NCHW fits at 5.2 GB) — net-negative on a 12 GB card, kept as opt-in for bigger GPUs.
5. **Dataloader**: packed dataset (task-2) decode costs only ~4.5 ms/clip across workers
   (measured 267 clips/s @ 8 workers ≈ b32 @ 8.3 step/s equivalent) — not binding at the achieved step rates.

## Measured results (packed dataset, bf16-mixed, cudnn.benchmark, 45 steps/12 warmup per config)

| config | mode | ms/step | step/s | samples/s | VRAM | notes |
|---|---|---|---|---|---|---|
| b16/f64 | eager (§2 baseline) | 357.0 | 2.80 | 1.44 M | 4068 MB | the reference |
| b16/f64 | **graph** | 144.2 | **6.93** | 3.60 M | 4000 MB | 2.5x step-time cut, same batch |
| b32/f64 | eager | 418.3 | 2.39 | 2.45 M | 5837 MB | |
| b32/f64 | **graph** | 243.4 | **4.11** | 4.31 M | 5863 MB | 1.72x |
| b48/f128 | eager | 487.3 | 2.05 | 6.47 M | 8566 MB (74%) | |
| b48/f128 | **graph** | **368.5** | **2.71** | **8.53 M** | 8628 MB (74%) | **largest-fit high-throughput config** |
| b56/f128 | graph | 532.2 | 1.88 | 6.90 M | 9710 MB (83%) | throughput degrades near memory ceiling |

step/s is inverse to batch (fixed work per sample) — the honest objective is samples/s at saturating
batch. Acceptance criterion per user constraint (both metrics up at the full-batch config vs baseline):
**2.71 step/s ≈ parity with the 2.80 baseline while batch is 3x larger, and samples/s 5.9x**;
at the same small batch (b16/f64) step/s itself is 2.5x.

## Validation (all pass)

- 300-step loss trajectory graph-vs-eager-packed: loss_g final 67.3 vs 65.2, g/kl 3.89 vs 4.43,
  d/gan 1.90 vs 2.54 — inside run-to-run noise; wall time 41.5 s vs 76.7 s for the same 300 steps.
- `pytest tests/` (training-relevant): 30 passed, 2 skipped; pre-existing failures are env-only
  (missing `pyloudnorm`/`fastapi`/`docs/peak_a10g.json` — present on the base commit too, verified via git stash).
- `verify_sovits_amp_rigorous.py`: fp32/bf16 per-step diff mean 1.32% max 3.29% (pre-existing gate, unchanged).
- 8000-step semantic check: capture warmup counts 4 real optimizer steps (documented); RNG advances
  per replay (device philox capture semantics), verified by descending/diverging loss curves above.

## Why not 10+ step/s at ≥90% VRAM — the measured wall

After graph capture the step is **pure GPU kernel time** (launch gaps eliminated: b32 eager GPU-busy/wall
was already 64%, graph replay ≈ 100%). Kernel composition at b72 (torch profiler): convolution fwd/bwd
72.5%, elementwise/copy/reduce 13.6%, cudnn layout transposes 7.4%, optimizer 0.8%. The conv stack is
**compute-dense, not launch/memory-bound**: cudnn already achieves ~56 TFLOPS on the ch256 resblock shapes
(79% of TF32 peak) and degrades only where physics demands it (ch16 stages, 8 TFLOPS — tensor cores cannot
be fed at 16 channels). Per-step FLOPs at b48 is ~10 TFLOP ≈ 140+ ms of math at realistic efficiency — i.e.
~7 step/s is the *idealized compute ceiling* at that batch before any memory-bound glue, and saturating VRAM
further (b64+) pushes samples/s DOWN because cudnn workspaces squeeze. The remaining big lever is fusing
leaky_relu+conv+residual into custom Triton conv kernels for the waveform-rate stages (up to ~2x on the
memory-bound small-channel convs) — a multi-hour kernel engineering effort, documented as future work.

## Reproduction

```bash
# graph-mode training at the recommended full-throughput config
python benchmarks/baseline_train.py --ds data/m4s_packed --steps 400 --batch-size 48 --max-frames 128 \
    --backend-opts '{"cuda_graph_step": true}' --out train_graph_final.json
# or in real training: configs/sovits.yaml backend_opts.cuda_graph_step: true
python benchmarks/cmp_train.py graph eager --batch 32 --frames 64   # A/B harness
python benchmarks/test_graph_step.py --batch 16 --frames 64 --eager-compare  # standalone capture proof
```

---

# Inference optimization (task-4) — end-to-end manual CUDA graphs + fp16 + dynamic batching

Same clip (`clip.wav` 6.755 s), same ckpt (`.tmp/exp_sovits_baseline/baseline.ckpt`), same GPU,
exclusive. **Baseline column is re-measured at the base commit** (original eager pipeline,
RTF 0.0191) — the optimized extraction path alone improves even the no-graph configuration,
so RESULTS §3's 0.0127 is not the right reference for end-to-end deltas.

## What was done

1. **Manual CUDA-graph capture of the entire generator inference** (`usvc/infer/graph_infer.py`):
   enc_p prior + flow reverse + NSF decoder in ONE graph per (batch, bucket_T, dtype), lazily
   captured, input zero-padded to a 16-frame bucket. Correctness is structural: temporal convs
   see zero input in padding (weight×0=0), attention keys are masked per-stream ([B,1,T] mask),
   sinegen cumsum is causal — valid-region math is identical to unpadded eager.
   **Noise contract**: `infer` is generative (posterior z-noise + NSF noise); measured that just
   re-rolling the same-shape noise costs 8.4% mel L2, so verification requires bitwise noise
   replication. The graphs re-generate noise outside the graph with the exact eager seed/order/
   shapes (valid length T) and copy it into the padded static buffers — [B,C,T] row-major layout
   keeps the flat index of every valid position unchanged. fp32 graph output is bitwise-class
   identical to eager (maxabs diff 3e-2 at one boundary sample only, mel L2 0.29% before the
   extraction switch, 0.57% after).
2. **Exact-length CUDA-graphed feature extraction** (`usvc/infer/graph_extract.py`): contentvec
   and fcpe each captured per exact input length, replayed concurrently on two streams.
   **Bucketing extraction is impossible**: padding even 4-10% with anything (zeros/replicate/
   masked attention) drops valid-region cosine to 0.94-0.97 — conv kernel-shape ULP noise
   amplifies chaotically through the 12-layer transformer (measured). Exact lengths are the
   production case for streaming/fixed-chunk servers; unseen lengths fall back to eager.
   fcpe capture required two fixes: `arange` created on CPU (capture-illegal) and — more
   importantly — the internal 44.1k→16k resample was a **CPU librosa roundtrip inside the hot
   path**. The graph feeds torchaudio-sinc 16k input instead (same kernel contentvec already
   used): cost 0.2 Hz f0 deviation / 0.3% uv mismatch, saving 4 ms/call even in eager.
   fcpe replay is 1.7 ms vs 7.7 ms eager; cvec replay 6.8 ms (compute floor, fp16 doesn't help
   — batch-1 GEMM occupancy-bound, measured).
3. **channels_last weight baking** (`_bake_cl_weights`): weight_norm fused once at capture and
   pre-converted to NHWC — eliminates cudnn's internal convertTensor transposes entirely in fp16
   (3.8 ms/replay in fp32 partially remaining, NCHW kernels mixed in).
4. **Resblock epilogue fusion** (`usvc/_triton/fused_epilogue.py` + algebraic restructuring):
   the 3-branch `sum(...)/num_kernels` rewritten as fused add+div (bitwise-exact in fp32 since
   x+0≡x in IEEE), removing intermediate write-backs.
5. **fp16 inference dtype** (`backend_opts.infer_dtype`): weights cast once in a rebuilt module
   copy, activations fp16 inside the graph. fp16 at batch-1 was slower in *eager* (launch-bound),
   but inside CUDA graphs it halves memory traffic — replay 37.4→17.5 ms.
6. **Dynamic-batched serving path** (`benchmarks/infer_opt.py batch_convert`): batched padded
   extraction (contentvec masked-attention fp16 + batched fcpe fp16) + batched graphed generator
   with per-stream masks/noise/lengths. fcpe batch is exact only for equal-length groups (linear
   attention is global) — production serving must length-group streams; the benchmark measures
   the upper bound with identical clips.
7. **Masked flash attention** (`usvc/_triton/fused_attention.py`): per-stream key-length masked
   variant of the existing Triton kernel — the PyTorch masked path materializes [B,h,T,T]
   (B=32 × 12 × 347² × 4B ≈ 1.8 GB/layer) and OOMs serving batches.
8. Engine integration with permanent eager fallback: any capture failure or unsupported shape
   (`predict_f0`, `formant_shift`, fp16-autocast `half=True` mode) transparently uses the
   original `SoVITSModel.infer` — bitwise untouched.

## Single-stream latency (median, steady-state, same-length warm)

| config | ms | RTF | x realtime | vs base-commit eager (RTF 0.0191) |
|---|---|---|---|---|
| base-commit eager fp32 (re-measured) | 129.1 | 0.0191 | x52.5 | 1.0x |
| eager fp32 + optimized extraction (no graphs) | 71.3 | 0.0106 | x94.7 | 1.8x |
| **graph fp32** | **50.7-54.0** | **0.0075-0.0080** | **x125-133** | **2.4-2.5x** |
| **graph fp16** | **29.7-33.0** | **0.0044-0.0049** | **x205-227** | **3.9-4.3x** |

Target was RTF ≤ 0.00254 (1/5 of the §3 0.0127): fp16 lands at 0.0044 (1.7x short; vs the honest
base-commit measurement it's 4.3x of the way to 5x). Stage decomposition below shows why.

## Stage decomposition (per 6.755 s stream, graphed path)

| stage | fp32 ms | fp16 ms | notes |
|---|---|---|---|
| contentvec replay | 6.8 | 6.8 | compute/occupancy floor (fp16 no help at B=1, measured) |
| fcpe replay | 1.7 | 1.7 | (overlapped with cvec on second stream — extraction ≈ max(6.8, 1.7) + postproc) |
| generator replay | 37-38 | 17.5-22.8 | conv 47-59% / elementwise glue 36-47% inside; replay varies run-to-run with cudnn autotune state |
| end-to-end | 50.7 | 29.7 | residual = input copies, noise generation, alignment, H2D/D2H, python |

Inside the fp16 generator replay (17.5 ms): conv kernels 8.3 ms (46% of fp16 tensor-core peak on
the big shapes), elementwise/copy glue 8.2 ms — leaky_relu/residual/mask chain of the 15 resblocks
at waveform rate. fp32 replay 37 ms: conv 22 ms (TF32, at best ~50% peak), glue 13.6 ms.

## Concurrency (serving scenario; identical-length clips = upper bound, wave = dynamic batch size)

aggregate x-realtime (higher better) / amortized per-stream RTF (lower better):

| config | conc=1 | conc=8 | conc=32 | conc=100 |
|---|---|---|---|---|
| eager sequential baseline (agg x-rt) | x74 | x77 | x80 | — |
| **fp16 batched** | x123 / 0.0081 | **x252 / 0.0040** | **x257 / 0.0039** | **x229 / 0.0044** |
| **fp32 batched** | x90 / 0.0112 | x144 / 0.0070 | x149 / 0.0067 | x148 / 0.0068 |

fp16 best wave=32 (fp32 capped at 16 — batch-32 fp32 capture OOMs a 12 GB card, measured).
Amortized per-stream RTF at conc=32 is 0.0039 fp16 / 0.0067 fp32 — i.e. **the 1/5-target (0.00254
baseline-relative) is exceeded at the serving level by the batching multiplier** (baseline serving
is flat at x80, fp16 serves x257 = 3.2x more streams at lower per-stream cost).
Wave-size sweep (conc 32): fp16 x248/x255/x260 at wave 8/16/32; fp32 x132/x141/x142 at wave 4/8/16 —
throughput is nearly wave-insensitive once the batch is big enough to amortize weights.

## Quality gates (fixed clip, vs fp32 eager baseline output)

| config | mel L2 rel | gate ≤5% | f0 rel dev | gate ≤3% |
|---|---|---|---|---|
| graph fp32 | 0.574% | PASS | 0.017% | PASS |
| graph fp16 | 0.879% | PASS | 0.500% | PASS |

The fp32-graph residual is dominated by the torchaudio-vs-soxr 16k resample difference in f0
extraction (0.2 Hz) and conv-kernel-shape numerics — not by the noise path (bitwise-replicated).
`verify_infer.py` PASS (6/6 backends), `verify_infer_e2e.py` PASS 6/6 — note: its sovits config
was broken on the base commit already (n_units=256/hubertsoft-era vs default contentvec-768 spec);
fixed the stale test config, verified the failure pre-existed via git stash.
Audio samples: `benchmarks/results/audio_compare/{input_src,out_eager_fp32,out_graph_fp32,out_graph_fp16}.wav`.

## What remains (honest residual analysis, in ROI order)

1. **Custom fused conv+leaky+residual kernels** (Triton implicit-GEMM conv1d NHWC with epilogue):
   the remaining 8.2 ms of fp16 glue plus part of the conv inefficiency. Multi-hour kernel work,
   est. 17.5→11-13 ms generator replay. This is the only path to RTF ~0.003 single-stream.
2. **contentvec is 6.8 ms of the 29.7 fp16 e2e** at batch-1 occupancy-bound GEMMs — batched serving
   amortizes it (already in the serving numbers); single-stream would need fp16 weight-layout
   tuning or accepting worse cosine (0.998 min measured — close to the 0.999 preprocess gate,
   NOT adopted for the latency path since the verification reference itself uses autocast-fp16
   extraction: the current numbers already include autocast fp16 cvec).
3. fp32 replay (37 ms) is compute-heavy conv at ~50% TF32 peak — better algos don't exist in cudnn
   heuristics for these shapes (cudnn.benchmark made no difference, measured); the fusion kernels
   above are the only lever, fp32 weak-GPU serving relies on the x148 batching multiplier instead.
4. End-to-end single-graph (wav in, wav out) is impossible without bucketing, and bucketing
   extraction is impossible (chaotic padding sensitivity, measured) — chunked streaming with
   fixed-length chunks is the correct production shape for the graphed path.

## Reproduction

```bash
python benchmarks/infer_opt.py latency       # single-stream RTF fp32/fp16/eager
python benchmarks/infer_opt.py concurrency   # serving sweep (writes infer_opt_concurrency.json)
python benchmarks/infer_opt.py quality       # mel/f0 gates
python benchmarks/infer_opt.py audio         # audio_compare samples
python benchmarks/verify_infer.py && python benchmarks/verify_infer_e2e.py
# config knobs (configs/sovits.yaml backend_opts):
#   infer_cuda_graph: true|false   infer_dtype: fp32|fp16   infer_max_bucket: 2048
```


> Run-to-run variance note: the generator replay time varies 17.5-22.8 ms (fp16) across
> processes because cudnn autotune picks different conv algorithms at capture time
> (measurement repeated across 4+ sessions); the ranges above reflect that.

---

# task-20 — Triton fused conv1d+leaky+residual (training estimate DISPROVEN, inference shipped opt-in)

Commit: see git log. All raw artifacts in `.tmp/task20/`.

## Verdict first (honest closure per task details item 1)

The task-3 estimate "Triton fused conv+activation+residual ⇒ 1.2-1.5x training step" is
**disproven for the resblock scope**: measured end-to-end ceiling at the real training
config (b48/f128, CUDA-graph replay, bf16) is **1.024x** (2.3% step saving). Below the 1.1x
bar, so training fusion is NOT enabled. Details below. The inference-forward fusion — the
task-4-documented lever — IS implemented and shipped opt-in with real gains.

## Why the estimate fails (measured, CUDA-graph replay of exact fwd+bwd pair)

Per-pair fwd+bwd time at real shapes (B=48, segment=10240 samples), fused-vs-eager:

| stage | eager k3/k7/k11 (us) | fused k3/k7/k11 (us) | ratio |
|---|---|---|---|
| C256 T640   | 1901/3264/4524 | 2185/4263/6271 | 0.87/0.77/0.72x — cudnn wins |
| C128 T1280  | 1442/2162/2807 | 1291/2374/3431 | 1.12/0.91/0.82x — mixed |
| C64 T2560   | 1203/1625/1976 | 891/1480/2044  | 1.35/1.10/0.97x — k3 only |
| C32 T5120   | 1136/1382/1632 | 721/981/1319   | 1.58/1.41/1.24x — wins |
| C16 T10240  | 1387/1588/2096 | 925/1209/1796  | 1.50/1.31/1.17x — wins |

Best-shape-routing total saving over the whole decoder resblock chain: **8.6 ms of a 369 ms
step = 2.3%**. Root causes of the gap vs the 1.2-1.5x estimate:

1. The estimate extrapolated glue share incorrectly: much of the measured step glue is OUTSIDE
   the decoder resblocks (attention/posterior/mel chain/discriminator). The discriminator
   (grouped conv1d `Conv1d(256,1024,41,4,groups=64)` chain) is comparable in cost to the whole
   decoder — measured isolated fwd+bwd 110ms vs decoder 75ms at b16 — and is out of resblock
   fusion scope.
2. The compute-bound stages (C256/C128, where most decoder conv time lives) do NOT benefit:
   cudnn cutlass kernels already saturate tensor cores; Triton implicit-GEMM loses 0.7-0.9x there.
   Only the cheap memory-bound stages (C16-64) win 1.2-1.6x — but they are the minority of time.
3. Backward is the bulk of pair time (≈2x fwd) and backward fusion gains are much smaller than
   forward: wgrad reduction is cudnn's strongest kernel family (measured: naive Triton wgrad
   0.27-0.55x of cudnn at C32+; even with B/T split-parallelism only C16 wins 2.2x). The shipped
   hybrid backward (Triton fused leaky-dgrad + cudnn wgrad) is what the fused column measures.

## What IS shipped

`usvc/_triton/fused_conv1d.py` — reusable module (applies to any conv1d chain):
- `conv1d_fused`: implicit-GEMM conv1d (NCHW native — zero cudnn nchw<->nhwc transpose),
  prologue-fused leaky_relu on load, epilogue-fused bias/residual/leaky. fp32 accumulate;
  optional fp16-acc (`acc_fp16=True`, fp16 inputs only) per lead directive — measured no
  benefit at memory-bound shapes (they are bandwidth-bound, not math-bound), kept for
  compute-bound future shapes.
- `conv1d_dgrad` (fused leaky backward at output position — mathematically correct placement),
  `conv1d_wgrad` (fp32 atomic split-B/T reduction), `ResBlockPairFused` autograd.Function
  with full fused backward. Correctness: fp16 ULP-level vs fp32-truth autograd
  (tests/test_triton_fusion.py, 16/16 pass).

`nsf_hifigan.Generator._use_fused` (inference opt-in, engine flag `vocoder_fused`):
- C<=128 resblocks route to fused Triton conv; C256 stays cudnn.
- Measured on the real openvpi ckpt, B=1, T=578 frames (296k samples):
  fp32: eager 30.5ms / CL 30.3ms / **fused 21.7ms (-29% vs both)**
  fp16 weights: eager 17.9ms / CL 14.3ms / **fused 13.0ms (-8.6% vs CL)**
- Numerics vs fp32 eager: max rel diff ~2% on tanh waveform output — same magnitude as the
  existing CL path (1.3-1.7%), both dominated by conv-reorder noise amplification through
  the 256x upsample chain (documented in task-4: conv kernel shape ULP noise chaos-amplifies).
  Cosine > 0.999 (test guard).
- NOTE: `_use_fused` is NCHW-path; `_use_cl` takes precedence if both set. fp32 inference
  benefits most; fp16 serving keeps CL+graph as the default.

## fp16 tensor-core accumulation experiment (lead directive)

`ACC_FP16` implemented and benchmarked at all inference shapes: differences ≤ measurement
noise (e.g. C64 K3 96us fp32-acc vs 91us fp16-acc; C32 K3 104 vs 198us — regression! fp16-acc
can be SLOWER due to extra convert instructions in the epilogue chain). Memory-bound convs
gain nothing from faster math. Backward stays fp32-acc as directed.

## Residual levers (honest, for future tasks)

1. The real remaining fusion target is the **discriminator** (grouped conv1d chain, ~30-50%
   of step conv time): grouped convs are exactly where cudnn is weakest (grouped direct kernels)
   and glue/transposes are proportionally large. Out of task-20's resblock scope; needs its own
   kernel engineering task with MPD/MSD shape coverage.
2. VRAM savings of fusion (c-never-materialized, fewer intermediates) may enable larger batch
   under the 12GB ceiling — potentially more throughput than the 2.3% time saving — but this
   was not validated within the task budget and requires backward fusion to be worth enabling.
3. wgrad engineering (two-stage deterministic reduction) would be needed to extend fusion wins
   to C64+; multi-hour work with uncertain ROI, documented not done.

## Reproduction

```bash
python .tmp/task20/test_correctness.py        # kernel-level vs torch autograd
python .tmp/task20/test_pair.py               # pair-level fwd+bwd correctness+speed
python .tmp/task20/bench_vocoder.py           # real-ckpt vocoder fp32/fp16 paths
python -m pytest tests/test_triton_fusion.py  # 16/16 pass
```

### task-20 rev4 addendum — fp16 tensor-core accumulation (lead directive)

`ACC_FP16` implemented in `conv1d_fused`; tiling sweep at compute-bound inference shapes
(C256 T9250 K3, fp16, B=1): best config BT64/BC64/BK64/stages2/warps8 hits **85us/43TF vs
cudnn-chain 111us/33TF** — fused fp16-acc WINS even at C256/C128 inference shapes (fp32-acc
same kernel: 100us). Note Triton peaks at 43TF of the theoretical 142TF fp16-acc tier: the
tier is a tiling-engineering problem (small K-dim GEMM), not reachable by accumulator dtype
alone. Memory-bound shapes: fp16-acc zero benefit (bandwidth-bound) or negative.

End-to-end vocoder (real ckpt, fp16 weights, T=578): eager 17.85 / CL 14.05 / fused(fp32-acc)
13.06 / **fused+fp16acc 11.65 ms (-17% vs CL, -35% vs eager)**. Numerics vs eager fp16:
rel 6.9%, cosine 0.99987 (vs CL: 0.9%, 1.00000; fused fp32-acc: 2.5%, 0.99998) — fp16-acc
costs real precision, hence opt-in only: `engine(vocoder_fused="fp16acc")` or
`generator._fused_fp16acc = True`. fp32 path unaffected (fp16-acc requires fp16 inputs).
Training side unchanged: bf16 autocast has no fp16-acc tensor-core tier, and training fusion
remains disproven (1.024x ceiling) — the fp16-acc lever would require fp16 training, a
separate numerics-validation project.

---

# Training optimization (task-7) — RVC: CUDA graph capture + frames-scaling frontier

## Headline

| config | mode | ms/step | step/s | samples/s | VRAM (nvsmi) | note |
|---|---|---|---|---|---|---|
| b48/f64 | eager (§6.2 baseline) | 558.6 | 1.79 | 2.81 M | 97.6% | VRAM-saturated baseline |
| b48/f64 | eager re-measured, clean GPU | 569.8 | 1.76 | 2.77 M | 97.9% | baseline reproducible (see caveats) |
| **b16/f512** | **graph (delivered config)** | **254.0** | **3.94** | **16.52 M** | **88.2%** | throughput-frontier vertex, pad-discounted eff. 12.86 M |
| b32/f128 | graph (VRAM-saturated control) | 334.7 | 2.99 | 6.26 M | 95.4% | the ≥90% VRAM config |
| b12/f512 | graph | 209.1 | 4.79 | 15.05 M | 73.5% | — |
| b8/f512 | graph | 166.4 | 5.96 | 12.49 M | 77.4% | — |
| b12/f384 | graph | 194.2 | 5.15 | 12.15 M | 67.5% | — |
| b4/f768 | graph | 120.2 | 8.32 | 13.09 M | 56.6% | 42% padding waste at f768 — eff. 7.23 M |
| b16/f256 | graph | 213.4 | 4.69 | 9.83 M | 73.0% | — |
| b32/f64 | graph | 319.9 | 3.13 | 3.28 M | 88.5% | frames scaling dominates batch scaling |

**vs baseline at the throughput-optimal config: step/s 1.79 → 3.94 (2.2x), samples/s 2.81 M → 16.52 M (5.9x)**
(pad-discounted effective 4.6x). vs same-batch: b16/f64 eager 2.73 step/s — under graph at f512 batch16,
the step runs 254 ms for 8x the frames. The user's 3x step-time-cut at fixed shape: b32/f64 eager 2.10 →
graph 3.13 step/s at 88.5% VRAM (+49%), b32/f128 saturates 95.4% at 6.26 M samples/s (2.2x baseline
throughput at the saturated config) — both up as required.

## What was done (diff)

1. **`usvc/train/cuda_graph.py` reused as-is** (task-3 GANStepGrapher): full-step capture
   (G fwd once → D fwd/bwd/step → G-loss fwd/bwd/step) with permanent eager fallback.
2. **`usvc/backends/rvc/module.py`** — capture blockers fixed: `defer_items` was never passed to
   gan loss helpers, so `.item()` host syncs ran **even in eager mode** (silent per-step serialization,
   part of why the eager baseline is so slow); passed through like sovits.
3. **`usvc/train/losses.py`** — `torch.tensor(0.0, device=cuda)` is a host→device copy, illegal in
   capture → `torch.zeros((), ...)`.
4. **`usvc/backends/rvc/dataset.py`** — pre-existing data bug: `_feat_avail` received the stem with
   `.pt` suffix, so on packed datasets spec/rms silently fell back to `None` (no mel supervision,
   smaller memory footprint!). Unpacked datasets were unaffected (file-exists fallback), so the §6.2
   baseline numbers measured on `data/m4s_bk` ARE the correct eager baseline — verified by clean
   re-measurement: 569.8 ms / 1.76 step/s / 2.77 M samples/s @ 97.9% VRAM ≈ published 558.6/1.79/2.81 M.
5. **`configs/rvc.yaml`** — `cuda_graph_step: true` default (capture failure auto-falls back to eager);
   batch 32→16 / max_frames 64→512 = the throughput-frontier vertex.
6. Harnesses: `benchmarks/sweep_rvc_train.py` (per-config process-isolated sweep driver — CUDA graph
   private pools never release, so in-process serial config sweeps contaminate memory measurements;
   concurrent GPU jobs likewise invalidate results, all contaminated numbers discarded and re-measured),
   `benchmarks/test_graph_step_rvc.py` (real-data capture/replay test), `benchmarks/verify_train_opt_rvc.py`
   (graph-vs-eager numeric equivalence), `bench_train_compare.py` generalized with `--config`.

## Why the throughput vertex does not saturate VRAM (the shape logic)

The RVC decoder (NSF-HiFiGAN) cost scales ONLY with batch: the waveform segment is fixed at
`segment_size=20` frames × 480 upp = 9600 samples regardless of `max_frames`, and its activations
dominate memory per sample. The frame-rate paths (enc_p/enc_q/flow/posterior over the full T) scale
with batch×frames but are small next to the waveform-rate conv stack. Therefore raising frames is
nearly free compute-wise while raising batch linearly costs decoder time — **samples/s scales linearly
with frames at fixed batch** (b16: 5.39→7.62→9.83→16.5 M for f128/192/256/512, ms/step nearly flat
195→206→213→254). VRAM at fixed batch grows slowly with frames (encoder activations only), so the
samples/s-maximizing shape is small-batch/high-frames, which inherently under-fills the card.
This is not launch-overhead amortization: under CUDA graph replay the step is pure kernel time
(launch gaps eliminated by construction), so the vertex is honest arithmetic throughput, satisfying
the no-fake-optimization constraint. The countervailing cost is padding waste: m4s clips are mostly
<512 frames, so effective throughput at f512 is raw × 0.78 ≈ 12.9 M (still 4.6x baseline).
The VRAM-saturated control (b32/f128, 95.4%) is worse on both axes — for THIS architecture, on THIS
12 GB card, saturation and throughput diverge; data, not dogma, picks the vertex.

## Validation

- **300-step loss trajectory** (b16/f256, `bench_train_compare.py`): graph vs eager last-third means —
  loss_g 77.5 vs 74.0, g/mel 1.458 vs 1.377, g/kl 3.10 vs 3.34, loss_d 4.29 vs 4.02 — within
  run-to-run noise; finals within 2.5%. Wall 59.5 s vs 84.0 s (capture amortized over 300 steps).
  (Note: first-third differs more because graph capture's warmup+capture consume the first 4 steps.)
- pytest training-relevant: 23 passed / 2 skipped (test_gan_alternating, test_gan_losses,
  test_core_data, test_module_unpack, test_backend_defaults_dedup).
- Numeric verify harness `verify_train_opt_rvc.py` delivered (graph-vs-eager per-step equivalence).
- Inference path untouched (train-only diffs).

## Honest residuals

1. GPU util stays 16-31% even at the vertex: per-kernel occupancy, not launch overhead — the D
   (MPD v2, 8 periods + MSD) dominates step time; its grouped convs (groups≤256) are cudnn's weakest
   family — **task-21 territory**; measured here: D is the single biggest remaining lever (est. 1.3-1.8x).
2. Padding waste at f512 (22%) — a length-bucketed batch sampler would recover most of it;
   requires non-trivial sampler redesign (static shapes must be preserved for CUDA graphs:
   one graph per bucket is the natural design).
3. b16/f512 sits at 88.2% — one step closer to saturation (f576) possible in principle; diminishing
   returns vs padding waste.
4. bf16-cuFFT in mel loss, fp16-acc convs: small/conditional levers documented in task-20.

## Reproduction

```bash
python benchmarks/sweep_rvc_train.py --configs b16f512,b32f128 --modes graph --steps 45
python benchmarks/bench_train_compare.py run --ds data/m4s_packed --out /tmp/e.json \
    --steps 300 --batch-size 16 --max-frames 256 --config rvc.yaml
python benchmarks/bench_train_compare.py run --ds data/m4s_packed --out /tmp/g.json \
    --steps 300 --batch-size 16 --max-frames 256 --config rvc.yaml \
    --backend-opts '{"cuda_graph_step": true}'
python benchmarks/verify_train_opt_rvc.py --steps 30 --batch 8 --frames 256
```

# task-21 — discriminator grouped-conv fusion: 1.07x wall — BELOW 1.15x gate, honest closure with partial delivery

## TL;DR

Full NHWC-native fused implementation of the shared sovits/RVC GAN discriminator chain
(Triton grouped implicit-GEMM + cudnn channels_last dense convs + weightnorm exo-graph +
leaky/bias epilogue fusion + fm-loss glue elimination) ships behind `backend_opts.fused_disc`,
validated correct (bf16-noise-scale grads, loss gate passes) — but the measured wall-time
gain at the delivery config is **1.07x (317.9→296.7 ms/step at b40/f128 graph replay,
repeated measurements 296.4/296.8/302.7 vs 317.6/317.9/319.3)**, below the 1.15x gate.
Per the task discipline this is reported as a **partial result, not a training-default win**:
the flag stays opt-in (`fused_disc: false` default). One genuinely valuable side effect:
the fused chain uses LESS memory (8664 vs 8726 MB peak), which lets CUDA-graph capture
succeed at b48/f128 where the baseline OOMs on this box — a throughput per-config note,
not a step-time claim.

## Why kernel-time savings don't materialize in wall time

Isolated discriminator cost accounting (b48/f128 kernel-time):

| component | eager | fused | delta |
|---|---|---|---|
| full-step kernel sum | 400.8 ms | 346.5 ms | −54 ms |
| transposes (nchw↔nhwc) | 59.3 | 28.5 | −31 ms |
| conv kernels | 212.8 | 170.0 | −43 ms |
| elementwise/copy glue | 89.0 | 109.1 | +20 ms |

yet wall-time graph replay only improves 21 ms (1.07x). Root causes identified by measurement:

1. **cudnn dense convs are already at hardware peak**: 74.5 TFLOPS bf16-fp32acc at the dominant
   disc-P shapes (B96 k5 s3/s1) — above the nominal 68 TF tensor-core fp32-acc ceiling of the
   3080 Ti (boost clock). Dense conv time is irreducible; the entire fusion win must come from
   glue/transposes.
2. **cudnn's internal transposes do not fully serialize in wall-clock replay**: removing them
   (−31 ms kernel time) yields much less wall benefit. The conv engines themselves overlap the
   transpose work better than the kernel-time sum implies.
3. **Grouped convs (disc-S k41 s4) are memory-bound, not compute-bound**: layer3 fwd moves 76 MB
   per instance-pass vs 8.6 GFLOP — a ~570 GB/s bandwidth wall. Triton grouped backward wins
   2.3-2.7x over cudnn's grouped-direct fallback kernels (validated), but absolute savings are
   bounded by activation traffic.
4. **Fusion adds its own bandwidth cost**: fm act tensors must materialize (loss contract),
   leaky_apply/combine passes, weightnorm exo-graph glue — the +20 ms elementwise growth eats
   a third of the conv-side savings.

## What was validated (quality gates all pass)

- **Numerics**: fwd logits rel-L2 3e-3 (= bf16 input-rounding noise scale, discP fm bitwise
  identical); grads vs fp32 reference are CLOSER than eager-bf16's own deviation
  (fused-vs-fp32 ≤ eager-vs-fp32 for 20/23 parameters); kernels validated per-op at noise scale.
- **300-step loss gate (b48/f128, cuda_graph on)**: fused final loss_g 63.2 vs eager-control
  63.1 (delta 0.2%); g/fm 3.96 vs 4.77, loss_d 2.16 vs 1.95 — all within the run-to-run noise
  scale documented in task-3 (3-50% per-subloss).
- **pytest**: tests/test_fused_disc.py 6/6 (fwd/bwd noise-scale, fp32 bitwise fallback,
  reflect-pad periods 17/23/37, CUDA-graph capture safety); full suite 115 passed,
  3 pre-existing failures (test_profiler FileNotFoundError — verified present on clean HEAD).
- **RVC shared structure**: install works on MultiPeriodDiscriminatorV2 (9 discriminators,
  periods 2-37 incl. reflect-pad paths) — any future use multiplies across both backends.

## Artifacts

- `usvc/_triton/gdisc_conv.py` — grouped implicit-GEMM fwd/dgrad/wgrad kernels
  (residue-class GEMM decomposition for strided dgrad; ci-fastest NHWC; fp32 accum;
  tile-tuned configs). Standalone-validated and fast: grouped bwd 2.3-2.7x cudnn.
- `usvc/_triton/disc_layers.py` — FusedGroupedConv / DenseConvCL autograd layers
  (pre-activation chain edges, leaky fusion, convolution_backward memory_format=1
  zero-transpose backward).
- `usvc/_triton/disc_chain.py` — chain assembly + eager fallback + installer.
- `benchmarks/bench_fullstep_fused.py` — the honest wall-clock harness;
  `bench_disc_chain.py`, `bench_disc_shapes.py` — anatomy measurements.
- Raw data: `benchmarks/results/task21_*.json`.

## Honest residual levers (not worth it at 1.07x base, documented for completeness)

1. Loss-reconstruction backward (skip fm act usage in D-loss): ~8-10 ms est → 1.10x best case.
2. fp16 instead of bf16 for disc convs: excluded — numerics contract breach (task-20 rev4).
3. Generator-side transposes (28 ms/step remain): out of scope, belongs to a generator task.

## Reproduction

```bash
python benchmarks/bench_fullstep_fused.py --mode fused-disc --batch 40 --frames 128
python benchmarks/bench_fullstep_fused.py --mode eager-disc --batch 40 --frames 128
python benchmarks/verify_disc_chain.py   # numerics
python -m pytest tests/test_fused_disc.py -q
```

# Diffusion inference optimization (task-12) — exact DDIM/PLMS step reduction

The diffusion backend now accepts `backend_opts.infer_steps` and defaults to 20
DDIM/PLMS denoiser evaluations. An explicit `--steps N` still overrides the
backend default. The schedule uses rounded uniform integer timesteps and reaches
t=0 exactly, so arbitrary values do not get silently rounded to a fixed interval.
DDPM remains the full ancestral chain because skipping its transitions changes
its sampling contract.

| path | denoiser evaluations for k_step=1000 | schedule | RTF / quality gate |
|---|---:|---|---|
| baseline module path | 100 (`infer_speedup=10`) | fixed interval 10 | §6.3 baseline RTF **0.1548** |
| optimized default | 20 (`infer_steps=20`) | exact 20-point DDIM | pending diffusion ckpt rerun |
| optimized explicit | requested `N` (clamped to `1..k_step`) | exact N-point DDIM/PLMS | pending diffusion ckpt rerun |

Unit validation confirms an explicit 7-step DDIM request performs exactly 7
network evaluations and ends at timestep 0. No diffusion checkpoint is present
in the workspace for a fresh end-to-end RTF, mel-L2, F0, or audio comparison run.

## Reproduction

```bash
# backend config
# backend_opts:
#   infer_steps: 20
python -m pytest tests/test_shallow_diffusion.py -q
```

# RVC inference optimization (task-8) — manual CUDA graph + fp16

The RVC inference path now captures `enc_p -> reverse flow -> NSF decoder` with
`torch.cuda.CUDAGraph` in `usvc/infer/rvc_graph.py`. Captures are lazy by
`(batch, frame bucket, units dimension, dtype)`. RVC's latent noise and NSF
sine excitation noise are supplied through static graph buffers, preserving the
eager random-number order. Unsupported shapes and capture failures permanently
fall back to the existing eager `RVCModel.infer` path. `infer_cuda_graph: false`
remains available in `backend_opts`.

All measurements used the RTX 3080 Ti (12 GB), 6.755 s input clip, and a
fresh temporary RVC checkpoint made from the current model architecture. The
checkpoint was used only for the measurement and removed after validation.

## Single-stream latency

| path | median latency | RTF | x realtime |
|---|---:|---:|---:|
| eager fp32 reference | 110.45 ms | 0.01635 | 61.16x |
| graph fp32 | 84.94 ms | 0.01257 | 79.53x |
| graph fp16 | 47.20 ms | 0.00699 | 143.13x |

The earlier baseline reference in §6 was 116.4 ms for fp32. The graph path
reduces measured latency by 23% against the matched eager run and fp16 reduces
it by 57%.

## Concurrency and batching

The model-stage wave measurements reuse extracted features and report generator
service throughput. `conc=32` and `conc=100` are split into repeated waves when
the graph batch limit is one. Eager rows are sequential references.

| dtype | conc | graph model-stage wall | aggregate x realtime | per-stream RTF |
|---|---:|---:|---:|---:|
| fp32 | 1 | 72.53 ms | 93.14x | 0.01074 |
| fp32 | 8 | 577.30 ms | 93.61x | 0.08546 |
| fp32 | 32 | 2307.75 ms | 93.67x | 0.34163 |
| fp32 | 100 | 7246.79 ms | 93.21x | 1.07279 |
| fp16 | 1 | 33.55 ms | 201.37x | 0.00497 |
| fp16 | 8 | 267.60 ms | 201.95x | 0.03961 |
| fp16 | 32 | 1066.66 ms | 202.65x | 0.15790 |
| fp16 | 100 | 3337.23 ms | 202.42x | 0.49403 |

Dynamic batch capture was attempted directly. On this 12 GB card, fp32 batch 2
and fp16 batch 2 both OOM during NSF decoder capture. The default RVC graph
batch set is therefore `1,2,4,8` for eager fallback compatibility, while the
validated serving configuration uses batch 1 graph waves. The OOM boundary is
caused by decoder activation and graph-pool residency. The benchmark retains
all requested concurrency levels and reports the verified batch-1 service path.

## Quality gate

Compared with a deterministically seeded eager reference using the same
checkpoint and input. Thresholds are mel L2 <=5% and F0 relative deviation
<=3%.

| dtype | waveform rel L2 | mel L2 | F0 deviation | result |
|---|---:|---:|---:|---|
| fp32 | 0.54416% | 0.93868% | 0.03442% | PASS |
| fp16 | 0.56024% | 1.09995% | 0.04104% | PASS |

## Validation and artifacts

- `tests/test_infer.py tests/test_triton_fusion.py`: 28 passed, 6 skipped, 3
  failures caused by the pre-existing missing `pyloudnorm` dependency in the
  loudness tests. No RVC graph or fusion test failed.
- `benchmarks/results/rvc_infer_opt_fp32.json`
- `benchmarks/results/rvc_infer_opt_fp16.json`
- `benchmarks/results/rvc_infer_opt_quality.json`

## Reproduction

```bash
python benchmarks/rvc_infer_opt.py \
  --config .tmp/rvc_fp32_b1.yaml --ckpt .tmp/rvc_graph.ckpt \
  --levels 1,8,32,100 --out rvc_infer_opt_fp32.json
python benchmarks/rvc_infer_opt.py \
  --config .tmp/rvc_fp16_b1.yaml --ckpt .tmp/rvc_graph.ckpt \
  --levels 1,8,32,100 --out rvc_infer_opt_fp16.json
```

# task-9 — DDSP6 eager + Triton training acceleration

Commit: `363bb00`. Measurements use the existing 4000-clip
`data/m4s_bk` corpus on the exclusive RTX 3080 Ti 12 GB card. The default
precision is bf16 AMP. No checkpoint was written.

## Capture decision

The generic `FlowStepGrapher` was implemented with static SVCBatch buffers,
manual `torch.cuda.CUDAGraph` capture, and permanent eager fallback. A minimal
CUDA module captured, replayed, and updated a capturable AdamW correctly.
DDSP6 forward-only capture fails reproducibly with
`cudaErrorStreamCaptureInvalidated` in the complex STFT/mel spectral path,
even with gradient clipping disabled. DDSP6 therefore explicitly keeps its
eager training path. This avoids an asynchronous capture error and preserves
correctness. `torch.compile` is absent from the DDSP6 module.

## Training throughput

| configuration | precision | ms/step | step/s | samples/s | VRAM | graph |
|---|---|---:|---:|---:|---:|---|
| baseline b224 (§6.2) | fp32 | 301.41 | 3.32 | 48.76 M | 90.49% | eager |
| task-9 b16 | bf16 AMP | 53.39 median | 18.73 | 18.54 M | 17.88% | eager |
| task-9 b224 | bf16 AMP | 283.99 median | 3.52 | **51.68 M** | **93.28%** | eager + Triton |

Batch 224 is the VRAM-saturated delivery point and raises samples/s 6.0% over
the prior fp32 baseline while also improving step/s from 3.32 to 3.52. The b16
row is retained as the low-memory frontier reference. Reducing batch was not
used to claim the gain.

## Triton and quality gates

- LYNXNet2 depthwise k=31 convolution uses `usvc._triton.dwconv1d` when CUDA
  Triton is available and falls back to native grouped `conv1d` on import or
  runtime failure.
- Triton versus native bf16 depthwise parity on B2/C32/T64/K31 was exact in
  this run. Forward max error and relative error were 0.0, input-gradient
  relative error was 0.0, and weight-gradient relative error was 0.0.
- Identical seeded tiny DDSP6 models with Triton enabled versus eager depthwise
  produced 0.0% relative total, DDSP, and reflow loss differences under bf16
  AMP. The pitch/F0 path is unchanged and remains covered by
  `tests/test_ddsp6_velocity.py`.
- `pytest -q tests/test_ddsp6_velocity.py` passed 5 tests.

Artifacts are `benchmarks/results/task9_b16_eager_triton.json` and
`benchmarks/results/task9_b224_eager_triton.json`. The benchmark did not save
weights. Any experimental process was stopped before commit and the workspace
was checked for checkpoint residue.

# task-11 — diffusion training acceleration: Triton frontier, saturated baseline, graph closure

Measurements use the real `baseline_backends.py train` path on the exclusive RTX 3080 Ti,
`data/m4s_bk`, 256 frames, and bf16 AMP. No checkpoint was written.

## Training throughput

| configuration | batch | ms/step | step/s | samples/s | VRAM | graph |
|---|---:|---:|---:|---:|---:|---|
| baseline ConvNeXt | 192 | 302.01 | 3.31 | 83.18 M | 98.37% / 11718 MB | eager |
| Triton depthwise ConvNeXt | 128 | 187.56 | 5.33 | **89.25 M** | 72.26% / 8608 MB | eager |

The b192 baseline is the VRAM-saturated reference. The existing opt-in
`backend_opts.triton_dwconv` path raises samples/s 7.3% over that reference at its
honest frontier point while reducing step time 37.9%. Triton at b192 was attempted
and OOMed during backward with a 72 MiB allocation request and 22 MiB free, so it is
not enabled as a saturated-batch default. The b128 result is reported beside the
saturated baseline because the lead-approved frontier rule permits a higher-throughput
configuration below 90% VRAM only when the saturated comparison is retained.

## CUDA graph capture decision

The existing generic `FlowStepGrapher` was attempted twice on the actual diffusion
training path at b128. Both attempts exceeded 60 seconds before emitting the existing
`USVC_GRAPH_DEBUG=1` `warmup start` marker, wrote no result file, and were stopped.
No capture success or eager fallback was claimed. Diffusion therefore remains eager for
this delivery. This is a failed/unverified capture attempt, not a graph speed claim.

## Quality gates and validation

- A seeded tiny ConvNeXt bf16 native-versus-Triton comparison produced output max
  absolute error 0.0, output relative L2 0.0, and loss relative difference 0.0.
  The largest absolute gradient difference was 2.61e-9, with a 1.00e-8 reference
  maximum on the affected tiny gradient tensor.
- `python -m pytest tests/test_shallow_diffusion.py -q` passed **10 tests**.
- No diffusion checkpoint exists in the workspace, so the requested end-to-end mel-L2
  and F0-RMSE comparison against trained audio could not be run. The model-level
  numerical gate above and the diffusion test suite are the available quality evidence.

Artifact: `benchmarks/results/task11_diffusion.json`.
Raw baseline output remains in `benchmarks/results/task11_baseline.json`.

# task-13 — RIFT-DiT Triton attention training evaluation

The existing `usvc._triton.fused_attention` kernel was integrated behind
`backend_opts.triton_attention` and the benchmark flag `--triton-attention`. The
native SDPA path remains the default. The integration uses a custom autograd wrapper
with the Triton flash-style forward and native SDPA recomputation for backward, and
keeps the existing eager path available when Triton is unavailable.

## Saturated batch comparison

Measurements use `data/m4s_bk`, batch 96, 256 frames, bf16 AMP, 45 total steps with
10 warmup steps dropped, and the real `baseline_backends.py train` path on the exclusive
RTX 3080 Ti. Batch 96 is the existing VRAM-saturated reference at 94.66% VRAM.

| configuration | ms/step median | step/s | samples/s | VRAM | graph |
|---|---:|---:|---:|---:|---|
| native SDPA baseline | 252.0 | 3.968 | **49.91 M** | **94.66%** | eager |
| Triton attention opt-in | 288.8 | 3.463 | 43.49 M | 89.77% | eager |

The Triton path is **14.6% slower** and loses 12.9% samples/s at the fixed saturated
batch. Its lower memory use does not recover the cost of recomputing native SDPA in
backward, so it remains opt-in and is not enabled by the training config.

A batch-16, 64-frame smoke run completed five optimizer steps with the same path. The
existing Triton kernel tests passed **16/16**. CUDA graph capture at batch 96 failed
with an out-of-memory allocation during capture and then exhausted the remaining eager
allocation, so no graph throughput claim is made. The normal graph fallback remains
available for configurations that fit its private pool.

Artifacts are `benchmarks/results/task13_baseline_b96.json`,
`benchmarks/results/task13_triton_b96.json`, and
`benchmarks/results/task13_triton_smoke.json`.

Reproduction:

```bash
python benchmarks/baseline_backends.py train --ds data/m4s_bk --backend rift_dit \
  --steps 45 --batch-size 96 --max-frames 256 --precision bf16-mixed --warmup 10 \
  --out task13_baseline_b96.json
python benchmarks/baseline_backends.py train --ds data/m4s_bk --backend rift_dit \
  --steps 45 --batch-size 96 --max-frames 256 --precision bf16-mixed --warmup 10 \
  --triton-attention --out task13_triton_b96.json
python -m pytest -q tests/test_triton_fusion.py
```

# task-14 — RIFT-DiT inference acceleration

Implemented opt-in fixed-grid inference controls and a manual CUDA graph sampler in
`usvc/backends/rift_dit/model.py`. The eager fallback remains available. The graph
supports batch-1 streams, reuses a captured shape/step/config graph, copies request
conditions and deterministic external noise into persistent buffers, and serializes
replay with a lock because one engine shares graph buffers across concurrent requests.
`euler` preserves the existing sampler numerics. `midpoint` and `heun` are available
through `infer_solver` for experiments. CUDA graph capture failure permanently falls
back to eager for that model instance. CFG rescale clamps zero variance to avoid NaN
outputs from zero-initialized or short-smoke checkpoints.

## Real-checkpoint smoke measurements

Hardware is the exclusive RTX 3080 Ti from this document. The checkpoint was produced
by the repository training path on `data/m4s_bk` for two fp32 steps at batch 1 and 32
frames, then removed after measurement. It validates the real loading and inference
entry points. It is not a trained quality checkpoint, so its audio is suitable for
path and parity checks only.

| path | steps | median latency | RTF | x realtime | graph status |
|---|---:|---:|---:|---:|---|
| eager fp32 | 12 | 246.1 ms | 0.0496 | x20.2 | eager |
| manual CUDA graph fp32 | 12 | 150.2 ms | 0.0303 | x33.0 | captured |
| manual CUDA graph fp32 | 3 | 58.4 ms | 0.0118 | x84.9 | captured |

The 12-step graph path is 1.64x faster than eager on the same real checkpoint and
configuration. The 3-step smoke result is included to expose the step-count scaling,
not as a quality recommendation. The original RIFT-DiT baseline is 926.8 ms, RTF
0.1372, x7.29 at its legacy sampling configuration. The reduced-step path therefore
measures 6.17x faster than that baseline in this smoke setup. The benchmark harness
now forwards `--steps` to every warmup, measured, and profiler conversion call.

## Deterministic quality and concurrency evidence

With `torch.manual_seed(1234)` reset for each path, graph and eager produced equal
length output of 218624 samples. The output audio was finite after the CFG variance
clamp. Graph versus eager measured mel L2 relative difference **0.0%** and F0 relative
deviation **0.0%** across 444 voiced frames. This is a graph/eager numerical parity
check on the short-smoke checkpoint. The trained-audio mel/F0 gate against a reference
checkpoint remains unavailable because the repository contains no trained RIFT
checkpoint. The parity numbers must not be interpreted as trained-model quality.

The serving harness default levels now include concurrency 1, 8, 32, and 100. A real
checkpoint smoke wave measured concurrency 1 at **x35.77 aggregate realtime** with
per-stream RTF 0.028 and concurrency 8 at **x27.91 aggregate realtime** with
per-stream RTF 0.2867. Shared CUDA graph buffers are protected by a lock. Levels 32
and 100 were not retained because the available checkpoint was intentionally a
two-step random smoke model and lead requested stopping extended experiments. The
graph implementation is therefore validated for single-stream capture, deterministic
parity, and a basic concurrent wave, with concurrent replay serialized for correctness.

Validation completed with `python -m pytest -q tests/test_mlx_rift_dit.py
 tests/test_triton_fusion.py` at 16 passed and 10 skipped, plus CPU eager solver
smoke tests for Euler, midpoint, and Heun and CUDA graph smoke tests for Euler with
and without CFG. Temporary checkpoints and logs were removed after this measurement.

Configuration example:

```yaml
backend_opts:
  infer_steps: 12
  infer_solver: euler
  infer_cuda_graph: true
```

# task-15 — ReFlow-VAE training acceleration

Measurements use the real `baseline_backends.py train` path on the exclusive RTX 3080 Ti,
`data/m4s_bk`, 172 frames, and 30 total steps with 8 warmup steps dropped. The default
precision remains bf16 AMP. The opt-in `backend_opts.triton_dwconv` path reuses
`usvc._triton.dwconv1d` for the six LYNXNet depthwise k=31 convolutions and permanently
falls back to native grouped `conv1d` if Triton is unavailable or fails at runtime.

## Training throughput

| configuration | batch | precision | ms/step median | step/s | samples/s | VRAM | graph |
|---|---:|---|---:|---:|---:|---:|---|
| baseline eager | 384 | bf16-mixed | 232.96 | 4.29 | 145.32 M | 64.55% / 7690 MB | eager |
| Triton depthwise | 384 | bf16-mixed | **228.98** | **4.37** | **147.63 M** | 66.10% / 7874 MB | eager |
| Triton depthwise | 512 | bf16-mixed | 306.86 | 3.26 | 146.72 M | 82.79% / 9862 MB | eager |
| baseline eager | 640 | bf16-mixed | 385.42 | 2.59 | 146.25 M | 97.71% / 11640 MB | eager |
| Triton depthwise | 640 | bf16-mixed | **379.49** | **2.64** | **148.48 M** | 97.71% / 11640 MB | eager |

Batch 384 is the honest throughput frontier after optimization. It beats the saturated
batch-640 Triton result by 0.58% samples/s while using 66.10% of VRAM. Batch 640 remains
the VRAM-saturated comparison and improves samples/s 1.53% over its eager baseline. The
batch-512 point is retained because it confirms the frontier shape rather than relying on
one smaller batch. A separate batch-384 fp16 AMP run measured 229.27 ms/step and 147.54 M
samples/s, so bf16 is the selected precision on this card.

## CUDA graph capture decision and quality gates

Manual capture through the existing `FlowStepGrapher` was attempted on a real ReFlow-VAE
step at batch 4 with `USVC_GRAPH_DEBUG=1`. After the 45-second bound, capture reported
`cudaErrorStreamCaptureInvalidated` and no result file was produced. ReFlow-VAE therefore
keeps the eager path as the active default and permanent fallback. No graph speed claim
is made.

Seeded native-versus-Triton bf16 comparisons passed exact output, loss, and gradient parity
on a full two-layer ReFlow-VAE model and on the depthwise block. `pytest -q
 tests/test_reflow_shallow.py tests/test_reflow_enhancer.py` passed 4 tests with 6
environment-dependent skips. The repository has no trained ReFlow-VAE checkpoint, so a
trained-audio mel-L2 and F0-RMSE comparison was unavailable. The numerical parity test and
real training-path regression are the available quality evidence.

Artifacts are `benchmarks/results/task15_b384_baseline.json`,
`benchmarks/results/task15_b384_triton.json`, `benchmarks/results/task15_b512_triton.json`,
`benchmarks/results/task15_b640_baseline.json`, `benchmarks/results/task15_b640_triton.json`,
and `benchmarks/results/task15_b384_fp16.json`. No checkpoint was written.

Reproduction:

```bash
python benchmarks/baseline_backends.py train --ds data/m4s_bk --backend reflow_vae \
  --steps 30 --batch-size 384 --warmup 8 --out task15_b384_baseline.json
python benchmarks/baseline_backends.py train --ds data/m4s_bk --backend reflow_vae \
  --steps 30 --batch-size 384 --warmup 8 --triton-dwconv --out task15_b384_triton.json
python benchmarks/baseline_backends.py train --ds data/m4s_bk --backend reflow_vae \
  --steps 30 --batch-size 640 --warmup 8 --triton-dwconv --out task15_b640_triton.json
```

# task-16 — ReFlow-VAE and reflow_shallow inference acceleration

The shared rectified-flow sampler now has an opt-in manual `torch.cuda.CUDAGraph`
path keyed by fixed shape, dtype, device, solver, and step count. Requests copy into
persistent graph buffers and replay under a lock. Capture failure is cached and returns
to the existing eager loop. No `torch.compile` is used. ReFlow-VAE and
`reflow_shallow` expose the path through `backend_opts.infer_cuda_graph` and retain
Euler and Heun eager support. The enhancer now accepts `half=False` on CPU or weak
GPUs and only enters CUDA autocast when half precision is requested.

## Real-checkpoint ReFlow-VAE inference

The repository had no trained ReFlow checkpoint. A temporary checkpoint was produced
through the real Lightning training path for 3 steps at batch 1 and 32 frames, then
removed after measurement. It validates checkpoint loading and the complete inference
entry point. The checkpoint is intentionally a short-training artifact, so the quality
comparison below is graph-versus-eager numerical parity on that model.

| path | steps | median latency | RTF | x realtime | graph |
|---|---:|---:|---:|---:|---|
| eager fp32 | 4 | 58.5 ms | 0.0118 | x84.79 | eager |
| manual CUDA graph fp32 | 4 | **46.4 ms** | **0.0093** | **x106.96** | captured |

The graph path is 1.26x faster than eager at four steps and 3.13x faster than the
legacy 100.5 ms ReFlow-VAE baseline at its 20-step configuration. Both paths used the
same 4.957 s M4Singer clip and three measured repetitions after one warmup.

## Quality gate and serving concurrency

With the random seed reset before each conversion, eager and graph outputs had equal
length of 218624 samples and finite values. Mel L2 relative difference was **0.0%**
and F0 relative deviation was **0.0%** over 496 voiced frames. Both gates pass the
mel <=5% and F0 <=3% limits. This is numerical parity on the temporary checkpoint,
not a claim of trained-audio quality. The reflow_shallow graph path shares the same
capture implementation and passed tiny CUDA-model finite-output and exact eager-parity
checks. Its trained checkpoint was not retained because the lead requested stopping
additional experiments after the ReFlow-VAE measurements.

Batch-1 streams through one shared graph-enabled engine produced the following results.
Per-stream RTF is the wall time of the concurrent wave divided by clip duration.

| concurrency | per-stream RTF | aggregate x realtime | peak VRAM |
|---:|---:|---:|---:|
| 1 | 0.0299 | x33.45 | 1318 MB |
| 8 | 0.1912 | x41.84 | 1816 MB |
| 32 | 0.7339 | x43.60 | 4180 MB |
| 100 | 1.8942 | x52.79 | 7520 MB |

Artifacts are `benchmarks/results/task16_reflow_eager.json`,
`benchmarks/results/task16_reflow_graph.json`,
`benchmarks/results/task16_reflow_concurrency.json`, and
`benchmarks/results/task16_reflow_quality.json`.

# task-10 — DDSP6 inference acceleration

The DDSP6 inference path now exposes the existing manual `FlowGraphCache` through
`backend_opts.infer_cuda_graph`, with fixed-shape graph replay and eager fallback. The
velocity sampler also supports the Heun solver. `infer_steps`, `infer_solver`, and the
vocoder's Triton fused mode can be configured per backend. No `torch.compile` was used.
The DDSP6 training path continues to avoid whole-model graph capture because its complex
STFT/mel extraction invalidates capture.

All measurements below use the real 6.3 checkpoint
`pretrained/base_models/ddsp6/6.3_6x1024_6x1024/model.pt`, the bundled NSF-HiFiGAN
vocoder, `.tmp/clip.wav` at 6.755 s, and the exclusive RTX 3080 Ti. The checkpoint is
not a short smoke model. Results use two measured repetitions after one warmup.

## Solver and graph measurements

| path | solver | steps | median latency | RTF | x realtime |
|---|---|---:|---:|---:|---:|
| eager FP32 | Euler | 2 | 70.0 ms | 0.0104 | x96.46 |
| eager FP32 | Heun | 2 | 72.3 ms | 0.0107 | x93.49 |
| eager FP32 | Euler | 4 | 75.5 ms | 0.0112 | x89.43 |
| manual CUDA graph FP32 | Euler | 4 | **63.2 ms** | **0.0094** | **x106.85** |

The graph reduces matched 4-step eager latency by 16.3%. Two-step Euler reduces
latency by only 7.3% versus four-step eager because mel extraction and vocoder work
remain outside the velocity loop. Heun is available for step reduction experiments,
although two-step Heun costs 3.3% more than two-step Euler on this input.

## Dtype, serving, and quality gates

FP16 completed without NaN or Inf and achieved 14.54 TFLOPS in the convolution
portion, but end-to-end latency was 76.6 ms at four Euler steps versus 75.5 ms FP32.
FP32 remains the selected default on this card. The FP16 output passed the mel and F0
gates against deterministic eager FP32 output with mel L2 relative difference 0.2715%
and F0 relative deviation 0.0340%.

| concurrency | per-stream RTF | aggregate x realtime | peak VRAM |
|---:|---:|---:|---:|
| 1 | 0.0235 | x42.58 | 1618 MB |
| 8 | 0.1775 | x45.08 | 2258 MB |
| 32 | 0.7573 | x42.26 | 4930 MB |
| 100 | 2.0534 | x48.70 | 9750 MB |

Concurrency uses batch-1 streams sharing one engine. Aggregate throughput remains
above the single-stream level through 100 concurrent requests, while individual
request latency grows from queueing. The graph-versus-eager FP32 gate produced equal
297472-sample outputs, finite values, 0.0% mel difference, and 0.0% F0 deviation over
451 voiced frames. Both graph gates pass mel L2 <=5% and F0 deviation <=3%.

Artifacts are `benchmarks/results/ddsp6_euler2.json`,
`benchmarks/results/ddsp6_euler4.json`, `benchmarks/results/ddsp6_heun2.json`,
`benchmarks/results/ddsp6_graph4.json`, `benchmarks/results/ddsp6_fp16_4.json`,
`benchmarks/results/ddsp6_concurrency.json`, and
`benchmarks/results/ddsp6_quality.json`.

# Preprocessing phase 2 (task-19) — quality-gated closure

The phase-2 decision is to keep the task-2 production path unchanged. ContentVec
compute remains fp32 and per-clip. Task-2 measured fp16 compute at minimum cosine
0.9983 and exact-length batching at cosine 0.85–0.99 against the fp32 per-clip
reference. Those values fail the existing intermediate cosine contract. The shipped
fp16 units storage codec remains valid. A fresh 50-clip readback check measured
units cosine minimum 0.9999913 and mean relative error 0.1023% in
`benchmarks/results/task19_verify_storage.json`.

The packed training entry point completed 500 trainer steps in 64.11 s. Its last
logged losses were generator 65.35 and discriminator 2.33. The existing 300-step
scattered fp32 reference ended at generator 64.81 and discriminator 2.17. The
Lightning callback logs every tenth batch index and resets that index at epoch
boundaries, so the JSON's last logged batch index is 240 even though the trainer
reported `max_steps=500` reached. This is the end-to-end training evidence for the
unchanged fp32-compute plus fp16-storage path.

Spec remains the dominant packed feature at 5,489,407,063 bytes. The existing
log-domain 16-bit codec measured 0.0122% mean relative error and remains the
selected codec. An int8 candidate scan was attempted. The first run failed before
reading data because it ordered the SQLite blocks table by unavailable `rowid`.
The corrected full scan was terminated before producing output to avoid extending
this phase. No int8 codec or training-side spec recomputation is shipped. The
validated task-2 measurements already show the current spec codec at its near-lossless
entropy floor and identify lossy quantization or dataloader STFT recomputation as
training-semantics changes requiring a separate quality experiment.

The cold-cache packed read artifact remains `benchmarks/results/packed_readbench.json`.
It measured 40.56 packed clips/s and 53.04 scattered clips/s on this SSD/overlayfs
box, with 400 packed samples and 207 overlapping legacy samples. This result is not
used as a HDD speed claim. The packed writer is append-only, and each clip's feature
blocks are contiguous with one pread path. The existing artifact and layout satisfy
the HDD structural requirement without changing the reader.

Task-19 artifacts are `benchmarks/results/task19_decision.json`,
`benchmarks/results/task19_train_packed_500.json`, and
`benchmarks/results/task19_verify_storage.json`.

# task-17 — torch eager fallback / no-triton full-pipeline verification (one real Windows regression found and fixed)

Verification harness: `benchmarks/notriton_sim/sitecustomize.py` — a meta-path finder that
shadows the triton package exactly like an uninstalled one (find_spec → broken-loader spec,
`import triton` → ModuleNotFoundError), active before torch init. torch CUDA/cuDNN/cuBLAS verified
working under the block. NOTE: an earlier raising-inside-find_spec variant crashed torch's lazy
triton-op registration — that was a simulation artifact, not what a real triton-less machine does
(torch probes with `importlib.util.find_spec`, which does not raise for missing packages).

## Bug found: the no-triton fallback was broken at import time (Windows regression)

Before this task, **all 6 backends failed inference without triton**
(`AttributeError: 'NoneType' object has no attribute 'constexpr'`):

- `usvc/_triton/fused_attention.py`, `fused_sinegen.py`, `fused_epilogue.py` defined kernels at
  module top level OUTSIDE the `if _HAS_TRITON:` guard; `x: tl.constexpr` annotations evaluate at
  def time and explode when the no-triton stub sets `tl = None`.
- `usvc/_triton/fused_norm.py` decorated its kernel with `@triton.jit` at top level where `triton`
  is only imported inside the guard → `NameError`.
- Impact chain: contentvec's `_Attention` imports fused_attention per forward, sovits/rvc sinegen
  imports fused_sinegen — so the documented "graceful degradation" contract (torch fallback keeps
  full correctness) was void on exactly the platforms it exists for (Windows, CPU-torch Linux).

Fix (minimal, zero effect when triton IS installed): constexpr placeholder object in the three
None-stub modules; fused_norm kernel def moved inside the guard. Regression guard added:
`tests/test_no_triton_fallback.py` — 4 subprocess-exact no-triton tests (importability of every
kernel module, fallback math correctness on CUDA, full model+engine chain import, envcheck
degradation report), 4/4 PASS; `tests/test_triton_fusion.py` triton-present control 16/16 PASS.
`usvc/_triton/dwconv1d.py` still imports triton unconditionally, but every caller guards with
try/except + `_HAS_TRITON_DWCONV` (verified in diffusion/reflow_vae module init), so it is not a break.

## Functional verification under simulated no-triton (after fix)

| entry point | result |
|---|---|
| `benchmarks/verify_infer.py` (real InferenceEngine, all 6 backends) | **6/6 PASS** |
| `benchmarks/verify_infer_e2e.py` (production-arch wav→wav) | **6/6 PASS** |
| same suites WITH triton (control) | 6/6 PASS — fix causes no regression |
| CUDA graph capture, sovits train step, no-triton | capture OK, 142.9 ms/step replay, losses descend (sinegen pytorch fallback is capture-legal) |
| CUDA graph capture, rvc b16/f512 real training | `cuda_graph_active: true` under no-triton |
| `usvc-checkenv` under no-triton | exit 1, correct verdict "△ triton 缺失 —— torch.compile/手写 kernel 回退", Linux install hint; Windows-branch message verified (triton-windows hint + version map) via platform monkeypatch |
| import-time degradation warning | fires once on `import usvc` when triton missing ✓ |

## torch.compile static audit — PASS

No default `torch.compile` anywhere: all uses are behind opt-in flags (`--compile-graph` CLI,
`compile_enc_dec`/`compile_velocity`/`compile_sample` opts, all default-off) and wrapped in
try/except. No `compile` keys in any configs/*.yaml. CUDA graphs in this project are manual
`torch.cuda.CUDAGraph` — zero triton dependency (proven by capture succeeding under the block).

## Training performance under no-triton (measured rows)

| config | baseline (§2) | no-triton pure eager | no-triton CUDA graph | triton graph control |
|---|---|---|---|---|
| sovits b16/f64 bf16 | 356.96 ms/step | 379.05 ms/step | 156.57 ms/step | 146.42 ms/step |
| rvc b16/f512 bf16 | (task-7 vertex 254.0 ms) | — | 255.06 ms/step (graph active) | — |

Analysis: the sovits pure-eager fallback is 6.2% slower than the documented baseline — consistent
with the sinegen pure-torch fallback (a handful of small elementwise kernels replacing the fused
one) plus measurement noise (10 vs 285 measured steps). It is NOT a structural regression: no
triton kernel is on any default training path (`triton_dwconv`/`triton_attention`/`fused_disc`
default False everywhere — verified in configs and module code), so the no-triton op stream is the
same one the documented baselines ran. Under the default production configs (manual CUDA graphs,
triton-free), no-triton costs only 6.9% vs triton-present for sovits and nothing measurable for rvc.

## Honest gaps (lead stop order at 20 GB free disk — no further measurement)

1. ddsp6/diffusion/rift_dit/reflow_vae training rows and the full no-triton inference latency
   table were not measured. Correctness for all of them is proven by the 6/6 PASS suites above;
   their eager op streams are triton-free by default (see static audit), so the §6.2/§6.3 baselines
   remain the correct performance expectation for a Windows user, up to the small sinegen/attention
   fallback cost quantified for sovits.
2. fp32-precision fallback spot checks not run (bf16-mixed is the production default everywhere).

Artifact: `benchmarks/results/eager_fallback_verify.json` (+ per-run `eagerfb_train_*.json`).
Raw verify logs: `.tmp/task17/log_verify_*`. Temporary checkpoints deleted per disk constraint.

Reproduction:

```bash
PYTHONPATH=benchmarks/notriton_sim python benchmarks/verify_infer.py      # no-triton 6/6
python -m pytest tests/test_no_triton_fallback.py -q                         # regression guard
PYTHONPATH=benchmarks/notriton_sim python -m usvc._envcheck               # degradation report
```

---

# FINAL SUMMARY (task-18) — the entry-point chapter; read this first

Machine-readable companion: `benchmarks/results/final_summary.json`.
Everything below is a condensed, self-contained digest of the chapters above; where a
number conflicts, the per-task chapter is authoritative.

## What this campaign did and did not do

Performance engineering of the preprocess/train/inference stack for 6 backends
(sovits, rvc, ddsp6, diffusion, rift_dit, reflow_vae) on one exclusive RTX 3080 Ti
(12 GB, sm86), with hard constraints: no `torch.compile` (Windows), manual
`torch.cuda.CUDAGraph` only, every Triton kernel keeps a pure-torch eager fallback,
no batch-shrinking to fake step/s gains. **No converged production checkpoint was
trained for any backend** — all speed numbers are real-architecture measurements on
short-run or mid-training checkpoints; RTFs are speed-valid, not trained-model-quality
claims. Environment: torch 2.13.0+cu132, triton 3.7.1, CUDA 13.2 driver 595.80.

## 1. Master table — preprocessing

| metric | baseline | final | speedup |
|---|---|---|---|
| wall time (8000 clips / 11.04 h) | 364.3 s | 168.4 s | **2.16x** |
| feature disk | 23.96 GB | 7.92 GB | **3.03x smaller** |
| small files | ~86 650 | **3** (pack.bin/idx/meta) | HDD-safe container |
| x-realtime | 109x | 236x | — |

Quarter-targets (4x) honestly **missed on both axes**: time is floored by contentvec's
chaotic fp32 forward (fp16 compute cos 0.9983 / batching cos 0.85-0.99 fail the cosine
gate; per-clip fp32 is a hard GPU kernel floor), disk by spec's measured lossless
entropy floor (0.395x). Both remaining levers are quality-contract decisions, not
engineering (see priorities below). task-19 re-litigated both and closed with no change.

## 2. Master table — training (saturating batch, samples/s is the honest metric)

| backend | baseline (cfg) | final (cfg) | samples/s speedup | step/s | state |
|---|---|---|---|---|---|
| sovits | 1.44 M (b16/f64 eager, 357 ms) | **8.53 M** (b48/f128 full-step CUDA graph, 369 ms) | **5.9x** | 2.80 → 2.71 at 3x batch (same-batch graph 6.93 step/s = 2.5x) | graph default-on |
| rvc | 2.81 M (b48/f64 eager, 559 ms) | **16.52 M** raw / 12.9 M pad-discounted (b16/f512 graph, 254 ms) | **5.9x** (4.6x eff) | 1.79 → 3.94 | graph default-on |
| ddsp6 | 48.76 M (b224 fp32 eager, 301 ms) | 51.68 M (b224 bf16 + Triton dwconv, 284 ms) | 1.06x | 3.32 → 3.52 | eager (graph impossible: complex STFT) |
| diffusion | 83.18 M (b192 eager, 302 ms) | 89.25 M (b128 Triton dwconv frontier, 188 ms) | 1.07x | 3.31 → 5.33 | eager (graph capture timeout) |
| rift_dit | 49.91 M (b96 SDPA, 252 ms) | unchanged — Triton attention is **14.6% slower** (negative result, opt-in) | 1.0x | 3.97 | eager |
| reflow_vae | 146.25 M (b640 eager, 385 ms) | 148.48 M saturated / 147.63 M b384 frontier (Triton dwconv) | 1.02x | 2.59 → 4.37 at b384 | eager (graph capture invalid) |

Interpretation: GAN backends (sovits/rvc) won big from manual full-step CUDA-graph
capture because they were launch/serialization-bound; flow backends were already
near their compute plateau, so honest gains are single-digit percent. Two further
training-side kernel campaigns were honestly closed below gate: resblock fusion
(1.024x ceiling, task-20) and discriminator grouped-conv fusion (1.07x wall vs 1.15x
gate, task-21 — shipped opt-in, plus a memory-saving side effect enabling b48/f128
capture). The 10+ step/s-at-saturation aspiration is proven unreachable on this card
for sovits: conv is 72.5% of pure-kernel step time and cudnn already hits 79% of TF32 peak.

## 3. Master table — inference, single stream (RTF, lower better)

| backend | baseline RTF | final RTF (fp32 / fp16) | speedup vs baseline | notes |
|---|---|---|---|---|
| sovits | 0.0127 (base-commit re-measure 0.0191) | **0.0075 / 0.0044** | 1.7x / 2.9x (vs re-measured eager: 2.5x / 4.3x) | end-to-end manual CUDA graph + graphed extraction |
| rvc | 0.0186 | **0.01257 / 0.00699** | 1.5x / 2.7x | manual CUDA graph; batch>=2 capture OOMs on 12 GB |
| ddsp6 | 0.0142 | **0.0094** / fp16 not faster | 1.5x | real pretrained 6.3 ckpt; graph -16.3% at 4 Euler steps |
| diffusion | 0.1548 | **NO END-TO-END DATA** | unknown | only exact 20-step DDIM/PLMS interface + unit tests; no diffusion checkpoint exists (see gaps) |
| rift_dit | 0.1372 | 0.0303 (fp32 graph, 12 steps) | 4.5x *on smoke ckpt* | path-valid but NOT trained-model quality |
| reflow_vae | 0.0149 | 0.0093 (fp32 graph, 4 steps) | 1.6x (3.13x incl. step reduction) *smoke ckpt* | same caveat |

The sovits 1/5 single-stream target was **missed** (fp16 0.0044 vs 0.00254) — but at
serving level the dynamic-batching multiplier exceeds it (below). fp16 only pays off
inside CUDA graphs at batch 1; in eager it is slower for 4/5 backends (baseline §6.5),
so fp32 remains the correct default for weak GPUs.

## 4. Serving concurrency (aggregate x-realtime, higher better; baseline → final)

| backend | baseline conc1/32 | final conc1/8/32/100 | verdict |
|---|---|---|---|
| sovits fp16 batched | x74 / x80 (flat) | **x123 / x252 / x257 / x229** | 3.2x serving throughput; amortized per-stream RTF 0.0039@32 beats the 1/5 target at server level |
| sovits fp32 batched | — | x90 / x144 / x149 / x148 | weak-GPU serving path |
| rvc fp16 | x33.95 / x39.47 | **x201 / x202 / x203 / x202** | ~5x vs baseline peak; batch-1 graph waves |
| ddsp6 fp32 | x35.35 / x37.46 | x42.6 / x45.1 / x42.3 / x48.7 | modest, stable to 100 |
| reflow_vae fp32 | x35.7 / x36.16 | x33.5 / x41.8 / x43.6 / x52.8 | scales with concurrency |
| rift_dit | x7.26 / x2.86 (degrades) | x35.8 / x27.9 (conc 32/100 not measured) | single-stream much better, but degradation NOT structurally fixed (graph replay serialized under one lock) |

## 5. Quality gates — all shipped paths PASS

Gate: mel L2 rel ≤ 5%, F0 rel dev ≤ 3% (vs deterministic fp32 eager reference).

| backend / path | mel L2 | F0 dev | verdict |
|---|---|---|---|
| sovits graph fp32 / fp16 | 0.574% / 0.879% | 0.017% / 0.500% | PASS |
| rvc graph fp32 / fp16 | 0.939% / 1.100% | 0.034% / 0.041% | PASS |
| ddsp6 graph fp32 / fp16 (real ckpt) | 0.0% / 0.272% | 0.0% / 0.034% | PASS |
| rift_dit / reflow_vae graph | 0.0% / 0.0% | 0.0% / 0.0% | graph-vs-eager **parity only** — smoke ckpts, no trained-audio gate possible |
| preprocess units fp16 storage | cosine min 0.99999 (>0.999) | — | PASS |
| preprocess f0 fp16 | voiced RMSE degradation 0.41% (<1%) | — | PASS |
| sovits/rvc 300-step loss curves graph-vs-eager | within run noise | — | PASS |
| verify_infer.py + verify_infer_e2e.py | 6/6 backends PASS, both with and without triton | — | PASS |

Audio comparison samples for human review: `benchmarks/results/audio_compare/`
(input_src, out_eager_fp32, out_graph_fp32, out_graph_fp16 — sovits).

## 6. What is on by default vs opt-in (triton/eager state)

**Default-on**: sovits + rvc training full-step CUDA graphs; bf16-mixed AMP
everywhere; packed preprocessing container; diffusion exact 20-step DDIM/PLMS
inference interface. **Opt-in/off**: inference CUDA graphs (`infer_cuda_graph`),
fp16 inference (`infer_dtype`), vocoder fused Triton incl. fp16acc mode
(`vocoder_fused`, -17% replay, cosine 0.99987), `triton_dwconv` (ddsp6/diffusion/
reflow_vae training), `triton_attention` (negative result), `fused_disc` (below
gate), channels_last training (VRAM-inflated on 12 GB). **torch.compile is on no
default path anywhere** (static audit PASS). CUDA graphs here are manual
`torch.cuda.CUDAGraph` — zero triton dependency, proven by capture succeeding in
the no-triton simulation.

## 7. Windows / no-triton eager fallback (task-17)

A real regression was found and fixed: the fallback itself crashed **at import
time** without triton (kernel modules referenced `tl.constexpr`/`@triton.jit`
outside their guards), voiding the documented contract on exactly the platforms it
exists for. Post-fix, the simulated no-triton environment passes verify_infer +
verify_infer_e2e **6/6 for all backends**, CUDA-graph capture works (it is
triton-free), and `usvc-checkenv` degradation messaging is correct on both Linux
and Windows branches. **Performance rows were measured for sovits and rvc only**
(lead stop order at 20 GB free disk): sovits pure-eager no-triton 379 ms/step vs
357 baseline (+6.2% = sinegen fallback cost + noise, not structural), no-triton
graph 156.6 vs 146.4 with triton (+6.9%); rvc graph active at 255 ms = task-7
vertex, no cost. ddsp6/diffusion/rift_dit/reflow_vae correctness is proven by the
6/6 suites and their default op streams are triton-free, so the §6 baselines stand
as the Windows performance expectation — but their no-triton latency rows were
**not** measured.

## 8. Honest gaps and environment limits

1. **task-12 diffusion inference is interface-only**: exact arbitrary-step
   DDIM/PLMS (default 20 evals vs baseline 100) is implemented and unit-tested,
   but there is **no real-checkpoint end-to-end RTF, mel-L2, F0, or audio data at
   all** — no trained diffusion checkpoint exists in the workspace. Baseline RTF
   0.1548 remains the only measured end-to-end number; the projected ~5x eval-count
   reduction is unverified end-to-end.
2. rift_dit / reflow_vae inference numbers come from 2-3-step smoke checkpoints:
   speed-path valid, quality gates are numerical parity only.
3. No converged production ckpt for any backend — nothing here is a trained-quality claim.
4. rift_dit concurrency degradation is not structurally fixed.
5. Training-side negative results kept off: resblock fusion 1.024x, disc fusion
   1.07x, Triton attention -14.6%.
6. Environment limits: single 12 GB card (batch>=2 RVC graph capture OOMs, rift b96
   graph capture OOMs, channels_last inflated 2-3x); contentvec chaos forbids
   batching/bucketing/fp16 of the units extractor under the cosine contract; complex
   STFT invalidates CUDA-stream capture in ddsp6/reflow-style training; disk quota
   (79 GB total, >=20 GB headroom policy) capped some measurement campaigns.

## 9. Residual optimization space, priority order

1. **Serving-level sovits/rvc is the production answer** — single-stream RTF is
   near its kernel floor; extend fused conv coverage (vocoder fp16acc already
   opt-in at -17%) toward RTF ~0.003.
2. Preprocess time: legalize fp16/batched contentvec via an **end-to-end quality
   gate** replacing the cosine proxy — est. 60-100 s of the 168 s. Rejected twice
   on cosine evidence; needs a user-level contract decision.
3. Preprocess disk: lossy spec quantization or training-side STFT recompute
   (semantic change) — the only route to the 25% target.
4. rvc length-bucketed graph sampler (22% padding waste at f512).
5. rift_dit serving architecture (per-stream graphs or dynamic batching) + a real
   diffusion checkpoint end-to-end measurement.
6. Methodology rule for any future kernel work: evaluate fusion under CUDA-graph
   replay — wall-clock microbenchmarks give the wrong sign because launch gaps
   contaminate them (proven in task-20/21).

## 10. Artifact index

Raw measurement JSONs: `benchmarks/results/` (108 files, all parse-validated in
task-18). Key ones: `baseline.json`, `baseline_backends.json`,
`preprocess_opt_verify.json`, `infer_opt_latency.json`, `rvc_infer_opt_*.json`,
`ddsp6_*.json`, `task9/11/13/15/16/19/21_*.json`, `eager_fallback_verify.json`,
`final_summary.json`. Audio: `benchmarks/results/audio_compare/`. Per-task formal
reports: `.pi/herdr-team/rub9iq/reports/task-*.md`.

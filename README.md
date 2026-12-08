# usvc

Unified SVC (Singing Voice Conversion) framework: shared preprocessing,
pluggable backends, single training & inference pipeline. Distilled from
seven reference projects into a clean, zero-legacy codebase.

**English** | **[中文](README_zh.md)**

Seven backends in one framework:

| Backend | Source project | Type |
|---------|---------------|------|
| `ddsp6` | DDSP-SVC 6.x | DDSP + Rectified Flow |
| `diffusion` | Diffusion-SVC | DDPM (WaveNet denoiser) |
| `rift_dit` | RIFT-SVC | Flow Matching (DiT) |
| `sovits` | so-vits-svc 4.1 | GAN (NSF HiFi-GAN) |
| `rvc` | RVC | GAN (NSF HiFi-GAN) |
| `reflow_vae` | DDSP-SVC reflow | Rectified Flow (standalone) |
| `reflow_shallow` | — | Shallow diffusion enhancer |

Shallow-diffusion enhancement is available for `rvc` and `sovits` via either
the `reflow_shallow` or `diffusion` enhancer.

## Install

### Linux (NVIDIA CUDA)

```bash
# 1. Install CUDA build of PyTorch first
pip install torch --index-url https://download.pytorch.org/whl/cu128
# 2. Install usvc
pip install usvc
```

Full-step manual CUDA Graphs, `bf16`/`fp16` AMP, `channels_last`, packed `mmap` datasets, and optional hand-written Triton kernels work out of the box — **zero `torch.compile` required** (no compilation stalls, identical pure-PyTorch speed on Windows). Run `usvc-checkenv` to verify.

### Windows (NVIDIA CUDA)

```bash
# 1. Install CUDA build of PyTorch first
pip install torch --index-url https://download.pytorch.org/whl/cu128
# 2. Install usvc (with optional GUI)
pip install usvc[gui]
```

All core GPU accelerations (manual CUDA Graphs, `bf16`/`fp16` AMP, `channels_last`, real-matrix STFT/iSTFT, packed dataset streaming) run in **pure PyTorch with zero `torch.compile` and zero Triton dependency** — Windows gets full parity out of the box.

### Apple Silicon (macOS MLX)

```bash
pip install usvc mlx
```

Native MLX preprocessing, training, and inference on Apple Silicon GPUs (M1–M4) with `fp16`/`bf16` AMP, `mx.compile`, and single-file packed containers (`MlxPackDataLoader`) optimized for external HDDs and unified memory.

### Pure CPU (no GPU required)

```bash
pip install usvc
```

All 6 inference backends (**6/6 PASS**, real-time capable on modern x86 AVX-512 CPUs), all 7 training backends (**7/7 zero-NaN**), and multi-process CPU preprocessing work out of the box with automatic CPU thread tuning, static `weight_norm` folding, and `channels_last`.

### Verify your setup

```bash
usvc-checkenv
```

Requires Python ≥ 3.10. Supports NVIDIA GPUs (Ampere+ recommended for `bf16` & `channels_last`), Apple Silicon (MLX), and pure x86/ARM CPUs.

### Pretrained weights

Base models (ContentVec, vocoder, F0 extractors) are **downloaded
automatically** on first use — no manual setup needed. To pre-download or
use a custom location, set ``USVC_PRETRAINED_DIR``.

SVC base models (for fine-tuning) are available from
[ModelScope](https://www.modelscope.cn/models/baicai1145/usvc-pretrained)
or [HuggingFace](https://huggingface.co/baicai1145/usvc-pretrained):

| Directory | Contents |
|-----------|----------|
| `pretrained/contentvec/` | ContentVec encoder (HF format) |
| `pretrained/nsf_hifigan/` | PC-NSF-HiFiGAN vocoder |
| `pretrained/hubert/` | HubertSoft (so-vits-svc 4.0) |
| `pretrained/rmvpe/` | RMVPE F0 extractor |
| `pretrained/fcpe/` | FCPE F0 extractor |
| `pretrained/base_models/` | SVC base models (ddsp6/sovits/rvc/rift_dit/...) |

```bash
# Download everything (optional — base models auto-download on first use)
# HuggingFace:
hf download baicai1145/usvc-pretrained --local-dir pretrained
# ModelScope:
modelscope download --model baicai1145/usvc-pretrained --local_dir pretrained
```

## Quick start

### Inference

```bash
# Convert a wav file (any backend)
usvc-infer input.wav \
    --config configs/sovits.yaml \
    --ckpt experiments/sovits/last.ckpt \
    --output output.wav \
    --trans 0

# With shallow diffusion enhancement
usvc-infer input.wav \
    --config configs/sovits.yaml \
    --ckpt experiments/sovits/last.ckpt \
    --shd \
    --reflow-config configs/reflow_shallow.yaml \
    --reflow-ckpt experiments/reflow_shallow/last.ckpt
```

### Training

```bash
# 1. Stage audio + init metadata
usvc-preprocess init data/myds --src /path/to/raw --sr 44100 --hop 512

# 2. Extract features (config-hash dedup: re-running skips done features)
usvc-preprocess run data/myds --backend sovits --device cuda

# 3. Train
usvc-train --config configs/sovits.yaml \
    --data-dir data/myds \
    --exp-dir experiments/sovits
```

## Performance

All benchmarks below are measured on real M4Singer audio with strict quality gates (zero NaN, mel L2 ≤ 5% vs `fp32` reference, F0 dev ≤ 3%, zero `torch.compile`).

### 1. NVIDIA RTX 3080 Ti (Zero `torch.compile`, Zero Quantization)

- **Preprocessing (8,000 clips / 11.04h M4Singer, `fcpe`)**: `364.3s → 49.9s` (**798× realtime**, **20.1×–85.8× faster** than unmodified upstream repos' `9.3×–39.8× rt`); feature disk `0.102 GB/h`, total packed dataset `0.248 GB/h` (**5.1×–8.5× smaller** than upstream `1.27–2.11 GB/h`).
- **Training (7/7 full-step CUDA Graph + `bf16` + `CL-train` + optional Triton fused kernels + `mmap` pack, zero NaN)** & **Inference (6/6 default `fp16` + CUDA Graph)** — compared against unmodified upstream repos (default out-of-the-box configs on the same RTX 3080 Ti & M4Singer audio):

| Backend | Preprocess vs Upstream (usvc: 798×) | Train speed | Train vs Upstream | Train VRAM | Infer speed (RTF) | Infer vs Upstream |
|---------|-------------------------------------|-------------|-------------------|------------|-------------------|-------------------|
| `reflow_vae` | **22.4×** (vs 35.7×) | **4,693× rt** | **7.3×** (vs 639×) | 9.25 GB | **~200× rt** (0.0050) | **17.4×** (vs 11.5×) |
| `reflow_shallow` | — (shared) | **4,127× rt** | — | 7.72 GB | — (enhancer) | — |
| `diffusion` | **85.8×** (vs 9.3×, crepe) | **2,056× rt** | **3.0×** (vs 683×) | 10.0 GB | **146× rt** (0.0068) | **42.9×** (vs 3.4×) |
| `rift_dit` | **28.8×** (vs 27.7×) | **1,839× rt** | **6.1×** (vs 300×) | 6.99 GB | **196× rt** (0.0051) | **115×**¹ (vs 1.7×) |
| `ddsp6` | **20.1×** (vs 39.8×) | **1,261× rt** | **1.9×** (vs 662×) | 7.52 GB | **104× rt** (0.0096) | **3.2×** (vs 32.5×) |
| `rvc` | **27.7×** (vs 28.8×) | **458× rt** | **57.3×**² (vs 8.0×) | 8.61 GB | **149× rt** (0.0067) | **64.8×**³ (vs 2.3×) |
| `sovits` | **62.3×** (vs 12.8×) | **383× rt** | **116.1×**² (vs 3.3×) | 8.65 GB | **207× rt** (0.0048) | **7.9×** (vs 26.1×) |

> ¹ Upstream RIFT-SVC defaults to 32 ODE steps with dual CFG; speedup includes both kernel/CUDA-Graph gains and default step/CFG differences.  
> ² Upstream `so-vits-svc 4.1` defaults to `batch_size=6` in `fp32` (10.2 GB VRAM) and `RVC` to `batch_size=8`; `usvc` unlocks VRAM-saturated batches (`bs=40` / `bs=24`) via `bf16` + activation compression + CUDA Graphs. Measured strictly by decoder clips/sec (excluding sequence-length coverage), pure compute throughput is **9.2×** (`sovits`) and **4.1×** (`rvc`).  
> ³ End-to-end RVC inference speedup is 64.8× (`2.9s` vs `45ms`); synthesis-only speedup is ~11× (`740ms`).

### 2. Pure CPU (Xeon Gold 6248 6c/12t AVX-512 & Dual EPYC 7532 64c / 8-NUMA AVX2, `CUDA_VISIBLE_DEVICES=""`)

- **Preprocessing (400 clips, `fcpe`)**:
  - **Xeon Gold 6248 (6c/12t)**: `690.3s → 158.9s` (**12.74× realtime**, **4.34× speedup**) via `contentvec`+`tta2x` structural dedup, OpenVINO FP32 ContentVec & FCPE, shared mel/spec STFT, and SMT-aware multiprocessing.
  - **Dual EPYC 7532 (64c / 8-NUMA, 15 GiB RAM)**: **`20.55× realtime`** (**3.0×** vs legacy 4×1t; NUMA + RAM-aware adaptive scheduling prevents OOM on low-RAM many-core hosts, plus `libgomp` `forkserver` deadlock fix).
- **Training (7/7 zero-NaN, CLI `--cpu-procs` Local-SGD)** & **Inference (6/6 PASS, persistent pool `--batch --cpu-procs`)**, plus automatic `avx512_bf16`/`amx_bf16` detection on newer CPUs:

| Backend | Xeon Train (3×2t) | EPYC 7532 Train (4×8t / 2×8t) | Xeon Infer | Infer speedup |
|---------|-------------------|-------------------------------|------------|---------------|
| `reflow_shallow` | **15.46× rt** | **25.51× rt** (4×8t) | — | — |
| `reflow_vae` | **16.63× rt** (`+jemalloc` 17.44×) | **22.96× rt** (4×8t) | **2.08× rt** (RTF 0.480) | 5.9× |
| `diffusion` | **5.01× rt** | **13.55× rt** (4×8t) | **1.78× rt** (RTF 0.561) | 8.4× |
| `rift_dit` | **8.09× rt** | **9.52× rt** (4×8t) | **0.87× rt** (RTF 1.154) | 15.7× |
| `ddsp6` | **5.76× rt** | **2.06× vs 1-proc** (4×8t) | **1.51× rt** (RTF 0.662) | 8.5× |
| `sovits` | **1.01× rt** | **1.17× rt** (2×8t, `+jemalloc` +7.4%) | **2.10× rt** (pool 3.31×) | 5.7× |
| `rvc` | **0.74× rt** | **0.94× rt** (2×8t) | **1.21× rt** (RTF 0.828) | 3.7× |

### 3. Apple Silicon M4 (MLX + Hand-Written Metal Kernels + 2T External HDD)

- **Preprocessing (1,500 clips / 2.06h on 2T HDD)**: `490.9s → 65.43s` (**113.44× realtime**, **7.5× speedup**; single `pack.bin`, **23.6× smaller** feature disk `0.094 GB/h`, `units_cos mean = 0.9997`).
- **Inference (`fp16` + `mx.compile` + Metal kernels, 5s clip, zero NaN, mel L2 ≤ 0.69%)**: `reflow_vae` **200.1×**, `ddsp6` **83.4×**, `frontend` **83.5×**, `rift_dit` **48.0×**, `vocoder` **40.5×**, `sovits` **36.3×**, `diffusion` **24.5×**, `rvc (48k)` **20.0×** (end-to-end `convert()` 5s/15s linear scaling: **14.0×–27.5× rt**).
- **Training (7/7 backends streaming off 2T HDD, `bf16` + `mx.compile` + Metal custom VJPs, zero NaN)**: `reflow_shallow` **125.3×**, `reflow_vae` **122.6×**, `rift_dit` **118.3×**, `diffusion` **114.0×**, `ddsp6` **56.8×**, `sovits` (full GAN) **5.48×**, `rvc` (full GAN) **4.08×** (MPD backward reaches **2.93 TFLOPS** near M4 peak).

## Backend comparison

| Backend | Domain | Sample rate | Hop | Units encoder | F0 default | Shallow diffusion |
|---------|--------|-------------|-----|---------------|-----------|-------------------|
| `ddsp6` | mel | 44.1k | 512 | ContentVec (TTA 2x) | FCPE | — |
| `diffusion` | mel | 44.1k | 512 | ContentVec | FCPE | — |
| `rift_dit` | mel | 44.1k | 512 | ContentVec (TTA 2x) | FCPE | — |
| `reflow_vae` | mel | 44.1k | 512 | ContentVec | FCPE | — |
| `sovits` | wav | 44.1k | 512 | ContentVec | FCPE | ✅ reflow / diffusion |
| `rvc` | wav | 48k | 480 | ContentVec | FCPE | ✅ reflow / diffusion |
| `reflow_shallow` | mel | 44.1k | 512 | — (conditioned on sovits/rvc mel) | — | is an enhancer |

**Mel-domain** backends sample a mel-spectrogram, then resynthesize via a
shared NSF HiFi-GAN vocoder. **Wav-domain** backends (sovits/rvc) generate
audio directly with an integrated GAN generator.

## CLI reference

```text
usvc-preprocess init   # Stage audio + init meta.json
usvc-preprocess run    # Extract features (units/f0/mel/rms)

usvc-train             # Train any backend

usvc-infer             # Offline inference (all backends)
  --config        -c   Backend config YAML
  --ckpt               Model checkpoint
  --vocoder-dir        Vocoder dir (mel-domain backends)
  --output        -o   Output wav path
  --trans              Pitch shift (semitones)
  --spk                Speaker ID
  --steps              Sampling steps (rift_dit / reflow / diffusion)
  --f0-method          rmvpe | fcpe (runtime override)
  --noice-scale        GAN noise scale (rvc/sovits)
  --formant-shift      Formant shift (semitones)
  --vocal-register-shift   Register shift (mel-domain, semitones)
  --resample-sr        Output resample rate
  --target-loudness    LUFS normalization before conversion
  --rms-mix-rate       Output RMS envelope match (0–1)
  --protect            RVC source-feature protection (0–0.5)
  --index-path         Feature retrieval index
  --cluster-path       Cluster model for retrieval
  --shd                Enable shallow diffusion (rvc/sovits)
  --reflow-config      Reflow enhancer config
  --reflow-ckpt        Reflow enhancer checkpoint
  --diffusion-config   Diffusion enhancer config
  --diffusion-ckpt     Diffusion enhancer checkpoint
  --k-step             Shallow diffusion k_step (20–1000)
  --t-start            Reflow ODE start time (0–1)
  --ds-cfg             Rift-DiT DS classifier-free guidance
  --spk-cfg            Rift-DiT speaker CFG
  --skip-cfg           Rift-DiT skip CFG
```

## Acknowledgements

This framework is built upon the work of these projects:

- [DDSP-SVC](https://github.com/yxlllc/DDSP-SVC) — DDSP6, reflow, LYNXNet
- [Diffusion-SVC](https://github.com/CNChTu/Diffusion-SVC) — DDPM, WaveNet denoiser
- [RIFT-SVC](https://github.com/Pur1zumu/RIFT-SVC) — Flow matching, DiT
- [so-vits-svc](https://github.com/svc-develop-team/so-vits-svc) — GAN, NSF HiFi-GAN
- [RVC](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI) — GAN, contentvec, retrieval
- [ContentVec](https://github.com/auspicious3000/contentvec) — Speech representation
- [NSF-HiFiGAN](https://github.com/openvpi/SingingVocoders) — Neural source-filter vocoder
- [RMVPE](https://github.com/yxliang20/RMVPE) / [FCPE](https://github.com/CNChTu/FCPE) — F0 extraction

## License

MIT

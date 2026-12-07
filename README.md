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

### 1. NVIDIA RTX 3080 Ti (Pure PyTorch / zero `torch.compile`)

- **Preprocessing (8,000 clips / 11.04h M4Singer, `fcpe`)**: `364.3s → 49.9s` (**798× realtime**, **7.3× speedup**, 92.6% GPU util); feature disk `2.17 → 0.102 GB/h` (**21.3× smaller**), total packed dataset `0.248 GB/h` (**12× smaller**).
- **Training (7/7 full-step CUDA Graph + `bf16` + `CL-train` + `mmap` pack, zero NaN)** & **Inference (6/6 default `fp16` + CUDA Graph)**:

| Backend | Train speed | Train VRAM | Infer speed | Infer RTF |
|---------|-------------|------------|-------------|-----------|
| `reflow_vae` | **1,896× rt** | 8.34 GB | **~200× rt** | 0.0050 |
| `reflow_shallow` | **1,812× rt** | 9.24 GB | — (enhancer) | — |
| `diffusion` | **1,381× rt** | 9.79 GB | **146× rt** | 0.0068 |
| `rift_dit` | **933× rt** | 7.21 GB | **196× rt** | 0.0051 |
| `ddsp6` | **747× rt** | 6.71 GB | **104× rt** (4-step) | 0.0096 |
| `rvc` | **364× rt** | 6.68 GB | **149× rt** | 0.0067 |
| `sovits` | **302× rt** | 7.73 GB | **207× rt** | 0.0048 |

### 2. Pure CPU (Xeon Gold 6248, 6c/12t AVX-512, `CUDA_VISIBLE_DEVICES=""`)

- **Preprocessing (400 clips, `fcpe`)**: `690.3s → 289.5s` (**7.0× realtime**, **2.38× speedup**) via process-parallel extraction, bucketed `contentvec` batching, and 3× `fcpe` dedup.
- **Inference (6/6 PASS, 3.7×–13.1× speedup)** & **Training (7/7 zero-NaN, 1.34×–2.17× speedup)**:

| Backend | CPU Train | Train speedup | CPU Infer | Infer speedup |
|---------|-----------|---------------|-----------|---------------|
| `reflow_shallow` | **11.19× rt** | 1.81× | — | — |
| `reflow_vae` | **9.49× rt** | 1.84× | **1.83× rt** (RTF 0.545) | 5.6× |
| `diffusion` | **5.01× rt** | 2.10× | **1.46× rt** (RTF 0.685) | 7.5× |
| `rift_dit` | **4.45× rt** | 2.17× | **0.72× rt** (RTF 1.383) | 13.1× |
| `ddsp6` | **3.96× rt** | 1.91× | **1.31× rt** (RTF 0.761) | 8.0× |
| `sovits` | **0.55× rt** | 1.49× | **1.73× rt** (RTF 0.579) | 4.7× |
| `rvc` | **0.39× rt** | 1.34× | **1.14× rt** (RTF 0.877) | 3.7× |

### 3. Apple Silicon M4 (MLX + 2T External HDD)

- **Preprocessing (1,500 clips / 2.06h on 2T HDD)**: `490.9s → 312.9s` (**23.7× realtime** on `main`; single `pack.bin`, **12.3× smaller** feature disk `0.181 GB/h`).
- **Inference (`fp16` + `mx.compile`, zero NaN, mel L2 ≤ 0.17%)**: `reflow_vae` **92.0×**, `frontend` **78.2×**, `ddsp6` **45.3×**, `rift_dit` **30.7×**, `vocoder` **24.9×**, `sovits` **22.4×**, `diffusion` **12.9×**, `rvc` **12.6×**.
- **Training (`bf16` + `mx.compile` + `async_eval` + `MlxPackDataLoader`)**: `reflow_vae` **141.0×** pure GPU / **136.4×** streaming off 2T HDD (98.8% GPU util), `reflow_shallow` **131.1×**, `rift_dit` **86.7×**.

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

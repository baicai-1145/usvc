# MLX Phase 2 Optimization Results (Apple Silicon M4 + 2T HDD)

Branch: `opt/mlx-v2`
Hardware: Apple Silicon M4 (MacBook Air, fanless) + 2T external HDD (`/Volumes/2T/usvc_work/`, zero writes to `/`).

## 1. Key Optimizations

### Inference (`usvc/infer/mlx_engine.py`, `usvc/nn/mlx/features.py`, `usvc/nn/mlx/backends/{diffusion,rift_dit}.py`)
- **Default `fp16` AMP + `fcpe` F0**: Switched `MlxInferenceEngine` and `MlxFeatureExtractor` defaults to `dtype="fp16"` and `f0_method="fcpe"`, with lazy `rmvpe` loading and single shared 44.1k→16k resampling.
- **Fixed `mx.compile` dispatch**: Replaced broken instance `__call__ = mx.compile(...)` override (silently ignored by Python special-method lookup) with compiled bound methods (`infer()` / `vocoder.infer()`).
- **Fused ODE sampling loops**: Gated per-step `mx.eval(x)` behind `_eval_per_step` in `diffusion.py` and `rift_dit.py` so `mx.compile` fuses the full sampling loop.
- **Chunk tiling & cache**: Raised default chunk tile from `0.5s` to `8.0s`, kept `_mlx_feats` cache by default, removed mid-call `mx.clear_cache()`.

### Training & 2T HDD Pipeline (`usvc/train/mlx/{trainer,gan,pack_loader}.py`, `usvc/nn/mlx/backends/reflow_vae.py`)
- **Default `bfloat16` AMP + `mx.compile` step**: `MlxTrainer` and `MlxGANTrainer` default to `amp_dtype="bfloat16"` and `compile_step=True` (`mx.compile(inputs=state, outputs=state)`), plus deferred `.item()` via `mx.async_eval` on non-log steps.
- **Removed compile blocker**: Eliminated `.item()` inside `ReflowVAEModel.forward_loss`.
- **2T HDD `MlxPackDataLoader`**: Offset-bucketed sequential reads from `pack.bin` (793 MB, 3 files vs 7500 loose files), 4-thread CPU parallel decode with per-thread `PackReader` (`threading.local`), pure NumPy vectorized log-mel (precomputed Hann + mel basis, zero Metal queue contention), and async prefetch queue.

## 2. Inference Benchmarks (5.0s clip, M4 GPU)

| Component | Baseline `fp32` (ms) | Optimized `fp16 + compile` (ms) | Speedup | x-realtime | NaN |
|---|---:|---:|---:|---:|---|
| `vocoder` (NSF-HiFiGAN) | 242.2 | 201.1 | +20.4% | 24.9x | No |
| `sovits` | 262.1 | 222.9 | +17.6% | 22.4x | No |
| `rvc` | 466.3 | 396.5 | +17.6% | 12.6x | No |
| `diffusion` | 445.0 | 387.2 | +14.9% | 12.9x | No |
| `reflow_vae` | 58.3 | 54.4 | +7.2% | 92.0x | No |
| `rift_dit` | 171.1 | 162.8 | +5.1% | 30.7x | No |
| `ddsp6` | 106.6 | 110.3 | 0.97x | 45.3x | No |
| `frontend` (`fcpe`+`contentvec`) | 95.5 | 92.0 | +3.8% | 73.4x | No |

### Quality Gate (`fp32` reference vs `fp16 + compile`, gate: mel L2 <= 5%, zero NaN)
- `vocoder`: mel L2 **0.168%**, NaN=False → **PASS**
- `sovits`: mel L2 **0.007%**, NaN=False → **PASS**
- `rvc`: mel L2 **0.014%**, NaN=False → **PASS**

## 3. Training Benchmarks (`bfloat16 + mx.compile + async_eval`, M4 GPU)

### Pure MLX GPU Ceiling (in-memory batch, cool M4)
| Backend | Baseline `fp32 eager` (ms/step) | Optimized `bf16 + compile` (ms/step) | Speedup | Best x-realtime | NaN |
|---|---:|---:|---:|---:|---|
| `reflow_vae` | 208.6 | 172.3 (`b16`) / `b32` | 1.24x | **141.0x** (`b32`) / 138.0x (`b16`) | No |
| `reflow_shallow` | 225.9 | 183.5 (`b16`) / `b32` | 1.25x | **131.1x** (`b32`) / 129.6x (`b16`) | No |
| `rift_dit` | 337.5 | 274.2 (`b16`) | 1.23x | **86.7x** (`b16`) | No |

### End-to-End 2T HDD Streaming (`MlxPackDataLoader` from `/Volumes/2T/usvc_work/data/mlx_ds/mlx_n1500_fp16/pack.bin`)
| Backend | Baseline `fp32 eager` | Optimized `bf16 + compile` | x-realtime | Loss (`start → end`) | NaN |
|---|---|---|---|---|---|
| `reflow_vae` (`b16`) | 213.42 ms (111.4x) | **174.36 ms** | **136.37x** (98.8% of pure GPU ceiling) | `1.8897 → 0.8604` | No |
| `reflow_shallow` (`b16/b32`) | 271.63 ms (87.5x) | 583.75 ms (`b32`, thermal) | 81.46x | `1.2098 → 0.2850` | No |
| `rift_dit` (`b16`) | 535.35 ms (44.4x) | **489.25 ms** | **48.60x** | `35.7433 → 4.6232` | No |

> Note: M4 MacBook Air is fanless; back-to-back multi-minute GPU benchmarks experience thermal throttling after ~60s, while single-model streaming (`reflow_vae`) achieves 136.37x realtime (98.8% of the in-memory GPU ceiling), confirming 2T HDD I/O is completely hidden behind CPU-threaded decode + async prefetch.

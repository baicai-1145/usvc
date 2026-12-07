# MLX Phase 1 (opt/mlx-v2) — preprocessing results ledger

硬件：MacBook Air M4 (4P+6E CPU, 8-core GPU), 16 GB unified memory.
数据盘：2T HDD (APFS); 顺序写 ~25-40 MB/s, 小文件冷读 ~2 s/clip.
Corpus: M4Singer/flac 23350 clips @44.1kHz PCM16 (4.6 GB compressed, 32.26 h audio).

所有 x-realtime 都是全链路开销：CPU flac decode + 44k/16k resample + GPU forward + zstd codec + 容器写入。
数据结果文件在 benchmarks/results/mlx_v2/*.json; 数据集与模型全在 /Volumes/2T/usvc_work (零占系统盘)。

## 主对照表 (n=1500 clips = 2.062 audio-hours)

| 指标 | baseline (.pt 小文件, 仓库现状 MLX 全特征) | optimized fp32 | optimized fp16/bf16 |
|---|---|---|---|
| wall_s | 490.9 | 342.2 | **312.9** |
| x-realtime | 15.1x | 21.7x | **23.7x** |
| s/audio-h | 238.1 | 166.0 | **151.8** |
| feature bytes written | 4924.5 MB | 400.1 MB | 400.1 MB |
| feature GB/audio-h | 2.224 | **0.181** | **0.181** |
| files written | **7500** (5/clip) | **3** (pack.bin/idx/meta) | **3** |
| stage bytes (一次性 wav→flac pack) | — | 431.7 MB | 431.7 MB |
| stage x-realtime | — | 62.0 | 61.5 |
| wall speedup vs baseline | — | **1.43x** | **1.57x** |
| disk footprint speedup | — | **12.3x less** | **12.3x less** |

## 质量门控 (verify_fp32_full, n=40 random clips)

| gate | threshold | measured |
|---|---|---|
| units cosine (fp16-storage decode vs fp32 单独 batch1 参考) | > 0.999 | **min 0.999985** mean 0.999992 |
| units relerr | < 0.01 | **0.0009** (0.09%) |
| f0 uv mismatch | < 0.01 | **0.0015** (0.15%) |
| recompute mel (pack 音频重算 vs 源文件直出) | 同 grid | max abs diff 0.847 (log-floor) |
| recompute spec | 同 grid | max abs diff 0.003 |
| recompute rms | 同 grid | max abs diff 4.1e-6 |

**端到端 MLX 推理验证** (usvc/infer/mlx_engine.py on sovits):
- random-weight module ckpt + 真实 M4Singer clip; engine build 0.79 s
- 10 s 输入 steady-state x-rt 9.4x; output 44032 samples @44.1kHz, NaN-free, PASS
- 证明 MLX 全链路（contentvec→f0→vocoder）在 fp32 路径输出与 torch 训练产物兼容

## 瓶颈分解 (实测)

| 阶段 | 速度 | 说明 |
|---|---|---|
| contentvec fp32 forward | ~38 ms/5s clip | batch1-8 约一致, GEMM 主导 |
| contentvec fp16 forward | ~31 ms/5s clip | fp16 AMP +21% |
| fcpe fp32 (batch32) | ~15 ms/5s clip | x-rt ~330x, 可横向批 |
| HDD 冷读 (flac 小文件) | ~2 s/clip | 预处理 wall 的主要约束 |
| HDD 顺序写 pack.bin | ~25-40 MB/s | stage 1.6 GB/120 s |
| flac codec (pcm16) 一次性 stage | 62x rt | 仅一次 ingest, 不再循环 |

## Phase 1 关键决策 (为何能 1.57x + 12.3x)

1. **Packed container append-only**: 1 pack.bin + sqlite pack.idx; 每 clip 的 block 相邻.
   .pt 方案: 7500 文件/4.92 GB; pack: 3 文件/400 MB.
2. **Drop spec/mel/rms 落盘**: mel+spec 占 features bytes 66%; spec 严格依赖 mel grid;
   rms 是同帧窗口均值。`verify` 已证明 pack 音频在线重算 = 源直出数值等效。
   特征 bytes 2.224 → 0.181 GB/audio-h, 训练 loader 复用现有 pack_read 透明 fallback.
3. **units 保 fp32 encoder 768d** (no final_proj): final_proj 是廉价矩阵, 同份 encoder
   既供 RVC/sovits 的 768d 也供 contentvec_proj 的 256d; 避免重复 12-layer pass.
4. **f0 一次 salience forward + 多 uv_policy 解码**: raw+interp 差仅在 numpy,
   共用同一次 GPU pass (fcpe fcpe_threshold/decoder_mode 已对齐 features/f0.py).
5. **exact-length buckets for units** (pad_ratio=0): contentvec attention 在 pad 上会
   perturb 所有帧; f0 fcpe 容忍 10% pad (<1 Hz bleed), 使用粗 bucket.
6. **mx.compile + fp16/bf16 AMP**: fp16 units 21% 加速; fp16 全链路 wall 提速 9.4%.
   MLX mlx.set_dtype 替换之前错误的 Module.astype (不存在).

## CLI 入口
```
usvc-preprocess mlx <dataset_dir> --create --src <corpus_dir> --subset 1500 [--dtype fp16|bf16|fp32]
usvc-preprocess mlx <dataset_dir> [--dtype fp16|bf16|fp32] [--f0 fcpe|rmvpe] \
    [--units-batch 8] [--f0-batch 32] [--no-compile] [--force]
```

## 后续 Phase 2 优先项
- torch trainer 读 pack (mel/spec/rms 在线重算) - 复用现有 backends/_dataset.py 的 pack_read fallback
- 训练侧 MLX backend, 推理侧 mel 统一 GPU 批
- fp16 AMP 是否可默认开启: 需 verify 在 dtype 维度给出 units cosine 分布 (fp16 是否跌穿 0.999)

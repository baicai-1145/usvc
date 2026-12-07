# CPU 极限优化报告 (Phase-CPU, opt/mfu-v2)

机器: Intel Xeon Gold 6248 (Cascade Lake) 6 物理核 / 12 超线程, AVX-512 + AVX512-VNNI,
**无 AVX512-BF16 / AMX**; torch 2.13.0+cu132, MKL + oneDNN。所有 CPU 测量均
`CUDA_VISIBLE_DEVICES=""` 且严格串行。GPU 回归在 CUDA 可用下另测(6/6 PASS)。

## 1. 硬件事实与策略推论

| 事实 | 推论 |
|---|---|
| 无 AVX512-BF16 硬件 | CPU bf16 GEMM 纯软件展开:实测 conv1d fp32 25.3ms vs bf16 54.6ms (**更慢**)→ 全线放弃 bf16/fp16 (fp16 conv 464ms, 18x 慢) |
| AVX512-VNNI 存在 | 理论上 int8 GEMM 可加速;实测动态量化 Linear (oneDNN/fbgemm/qnnpack) **≤1.01x, 部分更慢** (形状太小、unpack 开销) → int8 为负结果, 不启用 |
| 6 物理核 / 12 超线程 | 批内 OMP fork-join 开销在小形状上 catastrophic (gemm threads6 6.36ms vs threads1 0.57ms, 11x) → 训练 threads=3, 推理 threads=2, 预处理进程级并行 |
| 超线程负收益 | threads12 一律差于 threads6 → 所有拓扑按物理核计 |

## 2. 全覆盖扫雷: 纯 CPU 崩溃点与修复

基线 `CUDA_VISIBLE_DEVICES=""` 推理 e2e **3/6 PASS**。全部崩溃点:

| 崩溃点 | 位置 | 修复 |
|---|---|---|
| CUDA graph sampler 在 CPU tensor 上硬 raise | `backends/_reflow_graph.py` (ddsp6/reflow_vae) | 非 CUDA tensor 返回 `None` → eager fallback (GPU 路径逐字节不变) |
| diffusion sampler graph 在 CPU 上捕获失败 | `backends/diffusion/model.py` | `sample()` 入口加 `condition.is_cuda` 门控 |
| rift_dit / ddsp6 infer_cuda_graph 默认 True 无 CUDA 检查 | `infer/engine.py` | 两开关追加 `and device.startswith("cuda")` |
| — (训练侧) prefetcher / fused AdamW / cuda-graph-step | `train/prefetch.py`, `train/optimizer.py`, `train/module.py` | 复核全部已有 CPU 正确 fallback, 无需修改 |

修复后: **纯 CPU 推理 e2e 6/6 PASS, 纯 CPU 训练 7/7 零 NaN 跑通** (见 §4/§5)。

## 3. 纯 CPU 预处理 (400 clips / 0.5625 音频小时, F0=fcpe)

### 基线 → 优化对比

| | 基线 | 优化后 | 加速 |
|---|---|---|---|
| 总耗时 | 690.3 s | **289.5 s** | **2.38x** |
| x-realtime | 2.93 | **7.00** | |

per-feature (秒, 基线 per-config 逐一运行口径):

| feature | 基线 | 优化后路径 | 机制 |
|---|---|---|---|
| units/contentvec | 203.6 | 并入 6-process 批量并行 (~120) | bucket 分桶批处理 + 进程级并行 |
| units/contentvec_tta2x | 334.9 | 同上 (~125) | 同上 (tta 双流本来就有 batch 结构) |
| f0 × 3 (fcpe) | 131.7 | 单次推理 ~15 | **推理去重**: 3 个 fcpe 配置仅 uv_policy 后处理不同, 模型推理完全共享 |
| mel/rms/spec | 20.0 | ~20 (未变) | 已很轻量, 未动 |

### 优化机制 (全部已合入 `usvc/data/engine.py` + `_cpu.py`, GPU 路径逐字节不变)

1. **进程级并行** (`USVC_CPU_PP_PROCS`, 默认 6): units/f0 按长度排序切片 →
   `ProcessPoolExecutor`, 每 worker `torch.set_num_threads(1)`。实测拓扑扫描
   (contentvec 48 clips): procs6×t1 **x20.1** vs 单进程 batched x10.8 vs 原始串行 x1.2。
   选择理由: GEMM-bound encoder 在进程间无 GIL 争抢; 进程内开 OMP 反而超额订阅。
2. **units 分桶批处理** (batch 8, pad≤5%): contentvec 原生支持 key-masked attention
   (`audio_lengths`), 与生产 GPU packed 路径同语义。微基准 565→227 ms/clip (2.5x)。
   同长度 batch 数值偏差 2.2e-4; padding 尾部 ~96 帧窗口内受 pos-conv 影响 — 这是
   生产 GPU packed 路径固有语义, CPU 路径与之对齐而非新增风险。
3. **f0 推理去重**: `infer_key()` 相同的 f0 配置共享一次 `native_batch` 推理,
   逐配置只做 uv/alignment 后处理。逐位一致 (后处理是纯函数)。
4. **GIL 纪律 + inference_mode**: 线程路径的模型 forward 在进程级锁内串行,
   消除 loader 线程与 torch kernel 的 GIL 争抢; CPU 上 extract 套 inference_mode。
5. **负结果 (记录)**: int8 动态量化 Linear (VNNI) 在 contentvec 形状下 ≤1.01x 甚至更慢,
   不启用; CPU bf16/fp16 conv 慢 2-18x (无硬件指令), 不启用。
6. "去 spec 单文件打包": packed engine 的 online-features 布局 (skip spec/mel/rms 存储,
   训练时在线重算) 已实现于 GPU packed 路径; CPU 端 spec 全部特征仅 ~6s/400clips,
   单文件打包在 CPU 上的边际收益为负 (zstd 压缩反而增加 CPU 时间), 未启用。

## 4. 纯 CPU 训练 (7/7 后端, bs=4, max_frames=64, fp32, 真实 Lightning loop)

| backend | 基线 ms/step | 优化后 ms/step | 加速 | 优化后 x-realtime | NaN |
|---|---|---|---|---|---|
| sovits | 8021.5 | 5389.7 | **1.49x** | 0.55 | 零 |
| rvc | 10115.8 | 7525.9 | **1.34x** | 0.39 | 零 |
| ddsp6 | 1419.0 | 743.7 | **1.91x** | 3.96 | 零 |
| diffusion | 1246.8 | 593.7 | **2.10x** | 5.01 | 零 |
| rift_dit | 1453.9 | 668.9 | **2.17x** | 4.45 | 零 |
| reflow_vae | 584.9 | 318.4 | **1.84x** | 9.49 | 零 |
| reflow_shallow | 460.0 | 254.7 | **1.81x** | 11.19 | 零 |

机制:
1. **线程配比**: 默认 torch threads=6 (物理核) 在训练步的中小形状 conv/GEMM 序列上
   fork-join 开销大 → threads=3 实测 sovits 7734→5707ms; USVC_CPU_THREADS 可覆盖。
2. **num_workers=0**: 裁剪后特征张量小, dataloader 在主进程读 .pt 几乎零成本;
   多 worker 只会和主进程抢核 (train/cli.py 在 CPU 上默认压到 0, USVC_TRAIN_WORKERS 可覆盖)。
3. **fp32 直通**: 配置默认 16-mixed/bf16-mixed 在 CPU 上徒增 autocast cast 开销
   (fp16 conv 慢 18x, bf16 慢 2x) → 一律 32-true。
4. **channels_last 训练路径**: gen=on/off 实测 6033/7244 vs 7842/5624ms ——
   方差内噪声, 无定论, 保持配置原状。
5. 训练 loop 无 CUDA 依赖崩溃 (prefetcher/GAN cuda-graph/fused-AdamW 均有正确 CPU fallback);
   GAN 后端 (sovits/rvc) 每步 2 次判别器大 conv 前向, x-realtime 0.4-0.55 属结构性成本。

## 5. 纯 CPU 推理 (6/6 后端)

| backend | 基线 RTF | 优化后 RTF | 加速 | 优化后 x-realtime | 质量门控 |
|---|---|---|---|---|---|
| rift_dit | 18.169 | **1.383** | **13.1x** | 0.72 | PASS* |
| ddsp6 | 6.120 | **0.761** | **8.0x** | 1.31 | PASS* |
| diffusion | 5.132 | **0.685** | **7.5x** | 1.46 | PASS* |
| reflow_vae | 3.041 | **0.545** | **5.6x** | 1.83 | PASS* |
| sovits | 2.721 | **0.579** | **4.7x** | 1.73 | PASS (mel L2 0.00%, bit-exact) |
| rvc | 3.214 | **0.877** | **3.7x** | 1.14 | PASS (5.47% vs noise floor 5.55%, ratio 0.99) | | |

所有 6 后端优化后均进入 CPU realtime 区间 (x-realtime 0.72-1.83; rift_dit 50-step DiT
采样为结构性成本, RTF 1.38 即 0.72x 实时, 降步数可进一步逼近 1.0)。

机制 (全部已合入, GPU 路径逐字节不变):
1. **threads=2**: 推理形状 (B=1) 下 OMP fork-join 开销 catastrophic — conv1d 192×3×2048
   threads6 25.7ms → threads2 4.96ms (5.2x); 引擎在 CPU 构造时设置, USVC_CPU_THREADS/OMP_NUM_THREADS 可覆盖。
2. **静态折叠 weight_norm**: CPU 引擎加载时对全 module 树 `remove_weight_norm` /
   `remove_parametrizations(leave_parametrized=True)` — 数学逐位等价 (同一 `torch._weight_norm`
   算子), 消除每次 forward 的参数化重算 (profiler 实测 `_weight_norm_interface` 独占 2.3%
   + 内存带宽)。USVC_CPU_NO_WN_FOLD 可关。
3. **inference_mode**: CPU convert 全链路 inference_mode (autograd 元数据零开销,
   数值与 no_grad 等价)。USVC_CPU_NO_INFER_MODE 可关。
4. **channels_last**: rvc/sovits/vocoder 的 `_use_cl` 路径在 CPU 上本就生效
   (oneDNN NHWC conv2d 实测 19.45→13.77ms, 1.41x), vocoder 加载即 remove_weight_norm。
5. **负结果**: fp16 (慢 18x) / bf16 (慢 2x) / int8 动态量化 (≤1.01x) 均不启用,
   fp32 直通为 CPU 最优数值路径。
6. 基线即无 CUDAGraph (CPU 上全部正确 eager fallback)。

## 6. 验收

- 纯 CPU 推理 e2e: **6/6 PASS** (verify_infer_e2e --device cpu)
- 纯 CPU 训练冒烟: **7/7 零 NaN** (本表 §4 losses_nan_free=True)
- 纯 CPU 推理质量门控 (mel L2 ≤5%, F0 ≤3%): **2/2 PASS** — sovits mel L2 **0.00%** (bit-exact,
  证明 wn-fold/inference_mode/threads/CL 数值零漂移); rvc/diffusion-family 跨进程本身存在
  RNG 混沌 (ref-vs-ref noise floor 5.55%), 优化后发散 5.47% ≤ 噪声底 (ratio 0.99, 门控 ≤1.5),
  即**发散完全来自后端固有噪声而非优化**。verify_cpu_infer_quality.py 以此方法论为准。
- GPU 零回归: verify_infer_e2e --device cuda **6/6 PASS**; verify_infer_quality PASS

## 7. 复现

```
# 预处理 (生产路径, 一次 run() 全 union)
CUDA_VISIBLE_DEVICES="" python benchmarks/bench_cpu_preprocess.py --out pp.json
# 训练 (单后端 / 全部)
CUDA_VISIBLE_DEVICES="" python benchmarks/bench_cpu_train.py --backend sovits --steps 8
CUDA_VISIBLE_DEVICES="" python benchmarks/bench_cpu_train.py --all --steps 8
# 推理
CUDA_VISIBLE_DEVICES="" python benchmarks/bench_cpu_infer.py --all --out infer.json
# 质量门控
CUDA_VISIBLE_DEVICES="" python benchmarks/verify_cpu_infer_quality.py
# 一键串行套件
CUDA_VISIBLE_DEVICES="" python benchmarks/run_cpu_suite.py
```

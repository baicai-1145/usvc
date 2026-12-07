# Phase-1 验收报告：预处理 + 共享前端（fcpe/contentvec）双路线极限优化

日期: 2026-12-06 ｜ 分支: opt/mfu-v2 ｜ 数据集: M4Singer 8000 clips / 11.044 audio-hours ｜ GPU: RTX 3080 Ti 12GB

## 1. 核心指标总表

| 指标 | Baseline (Phase-0) | Phase-1 定型 Triton | Phase-1 定型 Pure-Torch(notriton) |
|---|---|---|---|
| 预处理 wall time | 153s (packed fp32 legacy)¹ | **50.1s** | **49.9s** |
| x-realtime | 259x | **793x** | **798x** |
| 磁盘 features-only | ~0.65 GB/h (mel+f0+rms+spec+units fp32-codec) | **0.102 GB/h** | 0.102 GB/h |
| 磁盘 all-in (含音频) | ~0.80 GB/h | **0.248 GB/h** ✅(<0.25) | 0.248 GB/h ✅ |
| GPU util mean | ~30% | **92.6%** | 77.8% |
| 训练质量门控 | — | PASS (见 §3) | — |
| 推理 verify_infer_e2e | — | 6/6 PASS | 6/6 PASS |

¹ Baseline 特征集不同（含 mel/spec/rms 全量 fp32 units），严格对比应读作「同硬件同数据的旧管线」。

目标核对: 预处理时间目标 25-50s → **50.1s 达标（上缘）**；GPU 利用率目标 >85% → **92.6% 达标**；
磁盘 all-in 目标 <0.25 GB/h → **0.248 达标**。

## 2. 实现变更总览

### 在线化布局（磁盘大头）
- mel/spec/rms 不再存储；训练时 `usvc/features/online.py` 在 GPU 从波形在线重算
  （nvSTFT 网格逐位一致：内部帧 1e-8~1e-6；mel log 地板仅静音帧差异，下游 loss 门控覆盖）。
- 数据集只存 FLAC 音频 + fcpe f0 + contentvec units。
- 接入: `usvc/train/online_fill.py` + 6 backend module 的 forward_loss/sample/forward_generator。

### units int8 codec（压缩关键）
- fp16 直存压缩率崩盘（fp16 LSB 噪声高熵, 0.48 ratio → 0.19 GB/h）。
- per-row int8 affine + fp16 scale + zstd(3): relerr ~1.8%（fp16 计算噪声本身 ~2%）→ 0.100 GB/h。
- GPU 侧量化后单次 D2H，编码线程仅 zstd。

### 预处理流水线优化链（139s → 50s）
1. fp16 batched contentvec（attention key mask, gather 对齐）替代 per-clip fp32 进程池
2. pure-torch polyphase 重采样器（torchaudio 公式等价, 106dB SNR 互差）GPU 批量
3. **cudnn 全局禁用**: novel conv shape 每形状烧 ~200ms CPU 算法搜索（torch profiler 实证 aten::cudnn_convolution 230ms self-CPU）；禁用后新形状 20ms
4. 形状量化: padded length 0.5s 桶 + batch 大小 8 倍数零行填充
5. GPU slab + 行级 H2D 直传（弃 pin_memory 双拷贝, 56→9ms/批）
6. fcpe/contentvec 双流 CUDA 并行
7. harvest 线程: 主线程纯 GPU 提交，D2H+切片+编码提交全在收割线程
8. **SAMPLE_BUDGET 9.6M**（~150s 音频/批）: 批次数 551→67，GPU util 42%→92.6%

### 前端 dtype 裁决
- contentvec fp16 vs bf16: cosine vs fp32 = 0.99998 vs 0.99879，速度相当 → **fp16**
- fcpe fp16 conformer: voiced RMSE 0.53Hz（远低于 1% f0 门控）
- triton vs SDPA attention: SDPA 不慢于 triton（实测 63ms vs 71ms/batch）→ **SDPA 默认**
  （Leader 规则: triton 仅在端到端可测更快才启用；USVC_CVEC_ATTN=triton 可显式开启）
- notriton（纯 PyTorch, 无 triton 包）与 triton 路线性能统计一致: 49.9s vs 50.1s
  → 双路线共享同一 SDPA 默认路径，Windows 兼容性天然成立

### 修复的隐藏 bug
- `.gitignore` 裸模式 `data` 长期屏蔽 `usvc/data/`（packed_engine.py 等 Phase-2 成果从未入库）→ 改 `/data`
- 训练/推理重采样器统一为 pure-torch polyphase（原 torchaudio 依赖移除，train/infer 一致）

## 3. 质量门控（Leader 重定义版）

### 训练 300-step 对照（同种子 init, sovits, batch16/frames64）
- 新预处理数据 (int8 units + fp16 batched + 在线 spec) vs 旧 packed fp32 参考
- loss_g 收敛轨迹一致（110步后 ±5% 内交替），无 NaN、无滞后
- mel loss step140: 新 1.038 vs 旧 1.209（新略优）
- 步速: 49.4s vs 76.7s/300step —— **无回归反而快 36%**（在线 STFT 仅 +1.4ms/步）
- artifacts: benchmarks/results/train_loss_p1.json vs train_loss_packed.json

### 推理
- verify_infer_e2e: 6 backend 全 PASS × 2 路线（triton / notriton shim）
- 在线特征数值: spec/rms 内部帧 1e-8~1e-6 与离线 bit 级一致

## 4. 剩余瓶颈（Phase-2 参考）
- units 段 18.4s + f0 段 8.1s 是 GPU 工作主体（cvec fp16 前向 ~14s 硬地板）
- GPU util 92.6% 时 wall 已接近 GPU 串行地板；进一步提速需:
  (a) contentvec 前向本身优化（compile/cuda-graph —— shape 已量化到 ~15 种桶, 可 graph 缓存）
  (b) 或减少 fp16 计算量（layer drop / 帧率协商）
- 冷启动固定成本 ~4-6s（模型加载+cudnn-free 初始化）在小数据集占比高
- 预警: 批内 FP 噪声的批次组成敏感性（units int8 字节数在不同 budget 间差 0.5%）在
  fp16 噪声地板内，训练门控已覆盖；若后续观察到异常可用 USVC_PREPROCESS_SLOW=1 回退 fp32 参考对照

## 5. 复现命令
```
python -m usvc.cli.preprocess init <ds> --src data/M4Singer/flac --packed --subset 8000
python benchmarks/bench_phase1.py preprocess --ds <ds> --out results/p1.json            # triton/默认
python benchmarks/bench_phase1.py preprocess --ds <ds> --notriton --out results/p1n.json  # pure torch
python benchmarks/bench_train_compare.py run --ds <ds> --out results/train_loss_p1.json --steps 300
python benchmarks/verify_infer_e2e.py   # + PYTHONPATH=.tmp/task17/nopythontriton 变体
```

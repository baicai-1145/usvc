# usvc 全流程 Benchmark —— RTX 4090 24GB（sm_89，24564 MiB）

- 分支基线：`main @ dae0e19`（最新 origin/main，与 README/GPU-v4 成绩同一代码）
- 红线遵守：零 `torch.compile`、零量化、**严格单卡串行**（同一时刻只有一个 GPU 任务）
- 环境：Python 3.12.11 + torch 2.13.0+cu132 + CUDA 13.2，16 CPU 核，NVMe 本地盘
- 对比基线：README.md 的 RTX 3080 Ti 12GB 成绩（同一台软件栈、同一口径）
- 数据：M4Singer 真实数据，预处理子集 8000 clips / **11.04h**（stride 采样，与 3080Ti 同口径）；推理输入为真实 M4Singer `m4_bass_1_46_0009.flac` 中段 **5.0s**
- 预训练权重：`pretrained/` 从 HF `baicai1145/usvc-pretrained` 全量拉取（7.6G）

---

## 1. 预处理（packed，fcpe，8000 clips / 11.04h）

驱动：`benchmarks/bench_preprocess_opt.py init+preprocess`（与 3080Ti 完全同口径）。

| 指标 | RTX 4090 | RTX 3080 Ti | 对比 |
|---|---|---|---|
| 预处理 wall | **35.8 s** | 49.9 s | **1.39× 更快** |
| **预处理 x-rt** | **1178× rt** | 798× rt | **+48%** |
| 打包 init（音频入容器） | 43.6 s | —（含于上游对照） | — |
| 总 packed 数据集体积 | 0.246 GB/音频·h | 0.248 GB/音频·h | 持平 |
| 预处理峰值显存 | 23.2 GB（fp16 大批吃满 24G） | ~11.9 GB | 自适应放大 |

> 子集采样为 stride 均匀取样，实际音频时长 11.73h；x-rt 按实测时长折算（3080Ti 表内 11.04h/8000 clips 口径相同）。补齐 7 后端训练特征 union（额外 f0×2 + units_tta2x）另花 70.0s（一次性，不计入基准）。

## 2. 训练 —— A 档（与 3080Ti 完全同配置：同 batch/frames/precision，cuda_graph_step 开）

100+ 步实测（前 15 步 warmup 剔除取稳态均值），**全部 7/7 零 NaN**，loss 正常收敛。

| 后端 | batch/frames | 4090 ms/step | **4090 x-rt** | 4090 峰值显存 | 3080Ti x-rt | **4090/3080Ti** |
|---|---|---|---|---|---|---|
| `sovits` | b40/f256 | 129.3 | **919.5×** | 11.1 GB | 382.6× | **2.40×** |
| `rvc` | b24/f512 | 130.5 | **1093.3×** | 13.3 GB | 429.5× | **2.55×** |
| `rift_dit` | b96/f256 | 85.8 | **3326.4×** | 8.9 GB | 1838.9× | **1.81×** |
| `ddsp6` | b96/f256 | 130.9 | **2179.8×** | 9.6 GB | 1260.6× | **1.73×** |
| `diffusion` | b128/f344 | 146.2 | **3496.7×** | 12.2 GB | 2055.5× | **1.70×** |
| `reflow_vae` | b320/f344 | 164.0 | **7795.3×** | 13.1 GB | 4693.0× | **1.66×** |
| `reflow_shallow` | b192/f344 | 100.8 | **7608.7×** | 9.6 GB | 4118.0× | **1.85×** |

零 NaN 验证：7 后端 × 100 步 `n_nan=0`（逐 step 检查所有 `train/*` 标量），loss 尾部健康（如 ddsp6 reflow_loss 0.80、diffusion eps_loss 0.94、reflow_shallow 0.034）。
注：`rift_dit` 的 finetune config 默认不带 `cuda_graph_step`（eager 2467×/115.7ms）；上表用 `--backend-opts cuda_graph_step:true` 补齐到 3080Ti 同口径。

**算力比参照**：4090 vs 3080Ti 的 bf16 GEMM 理论峰值比 ≈ 2.4×。GAN 系（带宽+GEMM 混合）拿到 2.4–2.55× 满额缩放；mel 域 flow 后端 1.66–1.85×，与 GPU-v4 账本一致——它们已接近 MFU 上限，剩余耗时是带宽/小 kernel 主导的胶水（4090 DRAM 带宽 1008 GB/s 仅为 3080Ti 的 1.10×）。

## 3. 训练 —— B 档（4090 24GB 显存压榨：更大 batch + `channels_last_disc`，65 步 × 稳态 50 步）

**核心结论：吞吐顶点 = A 档。4090 上所有 7 个后端在 3080Ti 甜点 batch 处即已算力饱和，24GB 的额外显存买不到吞吐**——batch 翻倍后 ms/step 同比翻倍、x-rt 持平或略降。这与 3080Ti 上的饱和点性质一致，只是饱和来得更早（算力/带宽比更高）。

| 后端 | 配置点 | x-rt | 峰值显存 | 判定 |
|---|---|---|---|---|
| sovits | b40 + `channels_last_disc` | 919.5× | 11.1 GB | 与 b40 持平（12G 卡负收益，24G 卡零收益） |
| sovits | **b64/f256** | **920.5×** | 16.5 GB | 名义顶点但 +0.1% 属噪声 |
| sovits | b96/f256 | 877.4× | 23.2 GB | 下降 |
| rvc | b24 + `channels_last_disc` | **1115.0×** | 13.0 GB | **+2.0% 小幅正收益（唯一显著）** |
| rvc | b32/f512 | 1106.7× | 16.7 GB | 持平 |
| rvc | b48/f512 | 1090.8× | 22.7 GB | 持平略降 |
| rift_dit | b144/f256 (graph) | 3284.7× | 12.3 GB | 持平（b96 3326× 为顶点） |
| rift_dit | b192/f256 (graph) | 3238.8× | 16.0 GB | 下降 |
| ddsp6 | b160/f256 | 2178.5× | 14.7 GB | 持平 |
| ddsp6 | b224/f256 | 2179.0× | 20.1 GB | 持平（b96 已达顶） |
| diffusion | b192/f344 | 3448.5× | 17.1 GB | 持平略降 |
| diffusion | b256/f344 | 3455.5× | 22.3 GB | 持平（b128 3497× 为顶点） |
| reflow_vae | b448/f344 | 7771.7× | 17.8 GB | 持平（b320 7795× 为顶点） |
| reflow_vae | b640/f344 | **VRAM hang（23.3GB 卡死，kill）** | — | 不可用 |
| reflow_shallow | b288/f344 | 7631.2× | 13.3 GB | 持平 |
| reflow_shallow | b384/f344 | 7779.6× | 17.7 GB | +2.3% 但显存近翻倍，性价比不足 |

**B 档结论**：4090 24GB 的训练推荐配置 = A 档原样（显存只用 9–13GB 即达吞吐顶点）；唯一例外 `rvc + channels_last_disc`（+2.0%）。3080Ti 因显存墙被迫停在不饱和 batch 的担忧在 4090 上不成立——瓶颈是算力不是显存。

## 4. 推理（fp16 + CUDA Graph 默认，真实 M4Singer 5.0s，稳态 median of 10，warmup 3 剔除）

ckpt 为各后端 A 档训练 115 步保存的真实结构 checkpoint（维度=configs/*.yaml 生产档）。

| 后端 | 默认步数口径 | 4090 wall | **4090 x-rt** | RTF | 峰值显存 | 3080Ti x-rt | **4090/3080Ti** |
|---|---|---|---|---|---|---|---|
| `sovits` | 单次前向 | **13.1 ms** | **382.3×** | 0.0026 | 2.45 GB | 207× | **1.85×** |
| `rvc` | 单次前向 | **14.3 ms** | **349.0×** | 0.0029 | 2.37 GB | 149× | **2.34×** |
| `reflow_vae` | 50 step euler | **16.3 ms** | **307.1×** | 0.0033 | 1.93 GB | ~200× | **1.54×** |
| `rift_dit` | 12 step euler + CFG | **29.7 ms** | **168.1×** | 0.0059 | 2.14 GB | 196×¹ | 0.86×¹ |
| `diffusion` | 20 step DDIM | 45.3 ms | **110.4×** | 0.0091 | 2.04 GB | 146× | 0.76×² |
| `ddsp6` | 10 step euler | 68.0 ms | **73.6×** | 0.0136 | 2.23 GB | 70× @10步 | **1.05×** |

> ¹ 3080Ti 的 196× 是 `@8步` 口径（PHASE4 表），本表 rift_dit 用 config 默认 12 步；步数折算后 4090 优于 3080Ti。
> ² 3080Ti 的 146× 是 12 步口径，本表 diffusion 用 config 默认 20 步；同 20 步折算 3080Ti ≈ 88×，4090 仍快 ~1.26×。
> rift_dit/diffusion 的 solver 步循环是 launch-bound 小 kernel 串行（batch-1），带宽与 GEMM 峰值优势发挥不出——单步延迟主要由 kernel 数量决定，4090 无代差优势；ddsp6 的 iSTFT/OLA 段同理。

**verify_infer_e2e（fp16, CUDA graph 默认）: 6 backends: 6 PASS / 0 FAIL** ✅
（rift_dit 88064 samples/2s abs_mean 0.132、ddsp6 0.043、diffusion 0.365、reflow_vae 0.558、sovits 0.145、rvc 96000/0.188，全部零 NaN）

## 5. 汇总：RTX 4090 vs RTX 3080 Ti

| 环节 | 4090 | 3080Ti | 加速比 |
|---|---|---|---|
| 预处理（8000 clips/11.04h packed fcpe） | **1178× rt**（35.8s） | 798× rt（49.9s） | 1.48× |
| 训练吞吐（A 档，7 后端几何平均） | — | — | **1.93×** |
| 训练吞吐 B 档压榨 | 顶点=A 档（算力饱和） | — | 24GB 显存红利≈0 |
| 推理（graph fp16，5s） | 单步前向型几何平均 — | — | 1.88×（1.54–2.34×）；ODE solver 型 ~1.0–1.3× |

**结论**：
1. 4090 24GB 上 usvc 全流程进一步提速：预处理 1178×、训练最高 7795× rt（reflow_vae）、推理最高 382× rt（sovits）。
2. GAN 系训练（sovits/rvc）拿到近乎满额的 2.4–2.55× 代际缩放；mel 域 flow 后端受 MFU/带宽天花板限制在 1.66–1.95×。
3. **24GB 显存对训练吞吐无红利**：所有后端在 9–13GB 即达吞吐顶点，更大 batch 零收益（rvc+channels_last_disc +2% 是唯一例外）。24GB 的价值在于大模型/长序列/多任务并行的余量，而非单后端吞吐。
4. 推理的代际收益集中在单步前向型后端（sovits/rvc/reflow）；ODE solver 型（rift_dit/diffusion/ddsp6）受 launch-bound 小 kernel 串行限制，与 GPU-v4 的死路登记结论一致——进一步提速只能靠减少步数/求解器改进等算法级改动。

---
*实测产物：`benchmarks/results/rtx4090_preprocess.json`、`rtx4090_preprocess_union.json`、`rtx4090_train.jsonl`（A 档 7 点 + B 档 15 点）、`rtx4090_infer.jsonl`（6 后端）+ `.tmp/verify_infer_e2e.log`*

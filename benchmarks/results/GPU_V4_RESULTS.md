# GPU-v4 真实 MFU 与显存带宽压榨（RTX 3080 Ti 12GB, sm_86, 11912MiB）
分支: opt/gpu-v4 ｜ 起点: origin/main @ 08e0b11 ｜ 基线: opt/gpu-v3 结果
红线: 无 torch.compile / 无量化 / 真实 TFLOPS+带宽口径 / 每轮复验 verify_infer_e2e

## Step 1 — 硬件实测峰值与全后端 MFU/带宽账本

### 实测峰值（docs/peak_3080ti.json，benchmarks/bench_peak_3080ti.py）
| 指标 | 实测值 | 理论值 |
|---|---|---|
| bf16 GEMM | **70.82 TFLOPS** | 68 (spec) |
| fp16 GEMM | 69.7 TFLOPS | — |
| fp32+TF32 GEMM | 37.29 TFLOPS | — |
| fp32 GEMM | 23.37 TFLOPS | — |
| bf16 conv (cuDNN) | 59.44 TFLOPS | — |
| DRAM copy/triad | **816.9 / 823.1 GB/s** | 912 (spec, 89-90% 可达) |

所有 MFU% 按 70.82 TFLOPS、带宽% 按 823.1 GB/s **实测峰值** 归一（不用宣传值）。

### 单步 FLOPs 精确核算（module-hook 级，benchmarks/gpu_v4_flops.py）
fwd 精确统计每个 Conv/Linear 发射；总步 FLOPs ≈ 3×fwd（GAN: fwd(G)+2×fwd(D)，bwd 2×fwd 规则）。
| 后端 | fwd GFLOPs | 步 FLOPs (x3) | 主导模块 |
|---|---|---|---|
| sovits | 2050.0G | **6.15T** | disc convs.4/3 (MPD 1024ch k5) 占 ~60% |
| rvc | 1809.5G | **5.43T** | disc convs.4 |
| rift_dit | 1001.0G | **3.00T** | ConvMLP mlp_proj/out 51.5G×2×8层 |
| ddsp6 | 2274.2G | **6.82T** | dense_out + LYNXNet |
| diffusion | 2468.8G | **7.41T** | pwconv1/2 |
| reflow_vae | 1992.0G | **5.98T** | conformer |
| reflow_shallow | 2430.2G | **7.29T** | net.4/net.6 |

### graph-replay 实测时延与真实 MFU（torch.profiler 逐 kernel 归因）
核算脚本 benchmarks/gpu_v4_ledger.py（chrome trace correlation-id 归因 kernel→aten op）。
sovits/rvc 基线 capture 在当前环境 OOM（gpu-v3 已是 12G 卡边）——这正是 v4 要解决的问题，
其 eager 时延仅供参考，优化后以 graph 口径复测。

| 后端 | ms/step | x-rt | TFLOPS | MFU% | 备注 |
|---|---|---|---|---|---|
| rift_dit (v3 基线) | 225.8 | 1263.7 | 13.3 | **18.8%** | copy 61ms+LN 24ms+elementwise 52ms = **61% 非计算** |
| ddsp6 (v3 基线) | 324.9 | 878.3 | 21.0 | 29.6% | elementwise 120ms(37%) 含 fp32 im2col 42ms STFT |
| diffusion (v3) | 270.8 | 1888.0 | 27.4 | 38.6% | gemm 104ms 内被 glue 包围 |
| reflow_vae (v3) | 270.7 | 3776.6 | 22.1 | 31.2% | conv_bwd 145ms(54%)! elementwise 74ms |
| reflow_shallow (v3) | 244.4 | 3137.5 | 29.8 | 42.1% | gemm 108ms conv_bwd 57ms |
| sovits (v3, eager) | ~380 | ~313 | ~16.2 | ~23% | conv_bwd 156ms + nchw↔nhwc 31ms + elementwise 83ms |
| rvc (v3, eager) | ~375 | ~381 | ~14.5 | ~20% | 同 sovits 结构 |

关键发现（torch.profiler 逐 kernel）：
1. **rift_dit 的"fp32 震荡"**：autocast 下 elementwise_affine=False 的 LayerNorm 永远输出 fp32
   （PyTorch 语义），而 rift_dit 全用无权重 LN —— 残差流被抬成 fp32，每个 LN 输出存 fp32、
   GEMM 前再 recast bf16：**775 次 aten::copy_/step ≈ 45-61ms/step（27%）**。
2. q/k 头 LN 在转置非连续张量上被迫 contiguous clone（48 次/step fp32 拷贝）。
3. sovits: cudnn nchwToNhwc+nhwcToNchw = **31.2ms/step（9%）纯布局搬运**。
4. sovits/rvc conv_bwd:fwd 时间比 ≈ 2.7:1（wgrad indexed GEMM 低效）。
5. reflow_vae 的 conv_bwd 145ms/step 占 54% —— 深度可分离 conv 反向 kernel 低效。

### cuDNN 9 Frontend 环境探测（nvidia-cudnn-frontend 1.34.0, backend 9.20.0）
- **conv+bias+leaky_relu 融合在 sm86 bf16 受支持，仅 NHWC 布局**（NCHW 无引擎）。
  FROST conv 引擎是 sm100-only；sm86 用 runtime fusion engines。
- 微基准（B40/C256/T64/K5）：torch nchw conv+lrelu 68.2us / torch nhwc 86.1us /
  **cudnn-fused 54.2us（快 1.26x）**，且省一次中间张量 DRAM 往返。
- leaky_relu_backward 在 frontend 可用；matmul/bias/activation epilogue 链可用。

---

## R1+R2: rift_dit —— 消灭 fp32 震荡 + 融合 LN 内核（1312→1546 xrt, +25.6%）

### R1: bf16 流入口 + unweighted-LN bf16 输出（`_ln_bf16`）
- 诊断：`input_embed` 末尾的 unweighted LayerNorm 输出 fp32，把整个 DiT block 流抬成 fp32；
  所有 LN 输出 fp32 存储 + 下游 bf16 GEMM 前 recast —— 775 copies/step。
- 修复：流入口 x 转 autocast dtype；5 处 unweighted LN 输出直接 bf16
  （LN 内部仍是 fp32 kernel，数学不变，只省纯 cast 搬运）。
- 30-step loss 轨迹 vs 基线：max rel diff **0.98%**（AMP 噪声级），无发散。
- 效果：1263.7 → 1312.1 xrt（+3.8%），峰值显存 10.83→9.99GB。

### R2: Triton 融合 LN+AdaLN 调制核 + 4D 任意步长 LN 核（`usvc/_triton/fused_adaln.py`）
- `ln_modulated`: y = LN(x)·(1+scale)+shift 单 kernel（fp32 统计，直接写 bf16，
  不再落 fp32 中间张量）；手写 backward（dx/dscale/dshift，atomic 归约），
  fp32 输出验证 max diff 3.8e-6，bf16 1-ulp（0.0078 rel，与 eager-cast 同级）。
- `ln_plain`（_LN4D）：支持任意外步长的 4D LN —— q/k 头 LN 直接读转置布局，
  **消灭 48 次 fp32 contiguous clone/step**；输出直写 bf16。
- DiTBlock 两处调制链 + attention q/k norm 全部接入，非 CUDA/无 autocast 自动回退原生路径。
- 30-step 轨迹 vs 基线：max rel diff 0.38%，末期 0.05% —— 收敛对齐。
- 100-step 零 NaN、loss 单调收敛（见门控节）。

| 阶段 | ms/step | x-rt | 峰值 VRAM | MFU% |
|---|---|---|---|---|
| v3 基线 b96 | 225.8 | 1263.7 | 10.8GB | 18.8% |
| R1+R2 b96 | **185.1** | **1541.8** | 8.86GB | 22.9% |
| R1+R2 b112 (新顶点) | 215.3 | **1546.3** | 10.2GB | — |
| b128 | — | — | capture OOM (11.1GB) | — |

vs gpu-v3 1226.9 xrt：**+26.0%**（b96 对 b96）。激活显存压缩让 b112 首次可捕获。
残余瓶颈（复测 profile）：GEMM 60ms（真计算）+ LN fwd/bwd 17.6ms +
dwconv wgrad 8.1ms + elementwise 残余 ~50ms —— 下一轮靶点：ConvMLP dwconv+LN+mlp 整块融合。


## R3: reflow_vae + rift_dit —— pointwise-conv-as-Linear 与 channels-last depthwise (+23%/+6.9%)

### R3a: reflow_vae ConformerConvModule channels-last 重写
- 诊断：conv_bwd 145ms/step (54%)。根因：**k=1 pointwise Conv1d 的 cudnn 反向不走 GEMM
  fast path**（落到 implicit-gemm conv 内核），而等价的 Linear 在 tensor core 上 30 TFLOPS。
- 重写：net 全程 channels-last [B,T,C]；pointwise conv1d → F.linear（行独立逐位同级，
  累加顺序差异与 cudnn autotune 同级）；GLU 换 dim=-1；depthwise 单独 transpose。
- 效果：270.7ms/3776.6xrt → 281.9ms/3626.8xrt（第一步，elementwise 尾巴抵消部分收益）。

### R3b: depthwise k31 → cudnn NHWC conv2d(1,k)
- 诊断：at::native depthwise fwd+grad_weight+backward 三兄弟 95.8ms/step (35%)，
  实测仅 ~7% DRAM 带宽。channels-last conv2d depthwise fwd+bwd 8.1ms vs NCHW 17.8ms。
- 接线（reflow_vae ConformerConvModule + rift_dit ConvMLP）：
  reflow_vae 281.9 → **220.0ms/4647.6 xrt（总 +23.0% vs v3）**，峰值 9.25GB。
  rift_dit 185.1 → **173.1ms/1648.7 xrt（总 +34.4% vs v3 的 1226.9）**。
- 门控：reflow_vae 100-step 零 NaN，loss 2.04 → 0.98 收敛 ✅；verify_infer_e2e 复验中。

### 自定义 CUDA depthwise（usvc/_cuda/dwconv_k.cu）—— 进行中
- fwd/dgrad smem-tile kernel 已达 2.7ms/pass（native 4.2ms，地板 0.44ms 还有空间）；
  wgrad 首版 atomic 设计错误且慢（104ms），重写中 —— cudnn CL 已够用，先不阻塞主线。

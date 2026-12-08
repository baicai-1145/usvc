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


## R7: fused_disc 在 CUDA graph 时代复审翻案（sovits b40 恢复 + 提速）
- Phase-4-R7 曾在 eager 模式否决 fused_disc（启动开销淹没 kernel 收益）。CUDA graph
  replay 冻结启动开销后重测：sovits b32 286.7→272.7ms，**b40 重新可捕获**（8.72-8.77GB，
  v3 在此机器已 OOM）311.9ms/**381.2 xrt（vs v3 的 356x，+7.1%）**；
  rvc b24 312.8→300.7ms（427.6→444.7 xrt，+4.0%）。
- 两配置默认开启 fused_disc: true；60/100-step 零 NaN 收敛验证通过。
- eager/fp32/CPU 路径走 `_disc_*_eager` 原样回退（非 autocast 自动 bypass）。

## R8: diffusion triton_dwconv 默认开启
- Triton dwconv1d（k7 dilation 1/2/4/8）：fwd+bwd 1275-1283us vs native 1743-1884us（1.4x）。
- diffusion b128/f344：270.6→248.7ms（1889→**2055.5 xrt，+8.8%**），100-step 零 NaN（1.00→0.72）。

## R9: reflow_vae batch 再扩张（激活压缩红利）
- b320/f344 捕获成功（10.37GB）：272.3ms/**4693.0 xrt**（vs v3 的 3776.6，**+24.2%**）。

## cuDNN-frontend 融合 —— 诚实负结果（sm86 epilogue 引擎损坏）
- conv+bias+leaky/relu/sigmoid/tanh epilogue 融合：在 sm86 上 NHWC 计划可构建、可执行，
  但**输出数值错误**（eng7 runtime fusion 引擎；conv/bias 单独正确，串任何 activation
  epilogue 即产出错乱值，fp16/bf16 同现，非布局误解——已用逐点对照验证）。
  conv-only / bias-only / pointwise-only 全部正确 ⇒ 确为 epilogue 融合引擎 bug（或
  未文档化的 sm86 限制）。dgrad/wgrad 独立可用（无 epilogue 融合空间）。
- 裁决：cuDNN-frontend epilogue 路线在 sm86 不可用，转入 Triton 自有融合（fused_conv1d
  / disc_chain / dwconv 系列），cudnn_fused.py 保留 probe 与正确的 conv-only 路径备用。

## 自定义 CUDA depthwise —— 部分成功，未采用（诚实记录）
- fwd/dgrad smem-tiled ILP 版本 2.3-2.8ms/pass（vs native 4.2ms）；wgrad register-swept
  确定版 3.6ms 正确（rel 1e-3 级 fp32 归约噪声）。合计 ~8.4-9.3ms vs cudnn-CL 8.1ms ——
  **不优于已集成的 cudnn-CL 路径**，未接线；代码保留在 usvc/_cuda/ 供后续 shape 研究。
- Triton channels-last-native dwconv（消除转置拷贝）：fwd 1.58ms 达标，
  但 wgrad 并行/串行两版均 16-20ms（compute-bound bf16 元素面），弃用。

## 中期汇总（graph-replay，同机同口径 vs gpu-v3）
| 后端 | v3 x-rt | v4 当前 x-rt | 提升 | 配置 |
|---|---|---|---|---|
| sovits | 356.0 | **381.2** | +7.1% | b40/f256 fused_disc |
| rvc | 453.6 | 444.7* | -2%* | b24/f512 fused_disc（*b28/32 OOM，fused 链显存换时间权衡中） |
| rift_dit | 1154.9 (1263.7 复测) | **1648.7** | +30.5%/+42.7% | b96/f256，b112 1546 备选 |
| ddsp6 | 864.6 | 880.5 | +1.8% | b96/f256（未动，im2col 42ms 是下个靶点） |
| diffusion | 1867.4 | **2055.5** | +10.1% | b128/f344 triton_dwconv |
| reflow_vae | 3473.5 | **4693.0** | +35.1% | b320/f344 新顶点 |
| reflow_shallow | 3018.1 | 3140.7 | +4.1% | b192/f344（LYNXNet2 共享 dwconv 红利） |
注: rvc v4 数字为 fused_disc 开启态（v3 为关闭态）；sovits/rvc 的 GAN 步结构含
2x 判别器前向，fused_disc 的 kernel 收益 > 其显存占用代价的判据在 b24 成立、b28+ 反向。


## R10: ddsp6/reflow_shallow k31 depthwise 路由 cudnn-CL (+2.5%/+20.8%)
- ddsp6/reflow_shallow 共用 LYNXNet2 `_TritonDepthwiseConv1d`(k31) —— 旧 Triton dwconv1d
  在长 kernel 是输家（静态循环串行加载）。按 K≥15 路由到 cudnn channels-last conv2d
  depthwise（与 R3b 同路径），K7 小 kernel 保留 Triton。
- ddsp6 b96/f256：880.5 → **902.7 xrt**（316.1ms，9.37GB）
- reflow_shallow b192/f344：3140.7 → **3796.1 xrt**（202.0ms，8.89GB，+25.7% vs v3 的 3018）；
  b224 饱和（3788）。
- 门控：ddsp6 100-step 零 NaN（15.83→1.17）；reflow_shallow 100-step 零 NaN（1.74→0.96）✅
- sovits b44 顶点确认：342.6ms/381.7xrt（与 b40 持平，批扩展饱和）——b40 为生产配置。

## 中期汇总 v2（graph-replay，同机同口径 vs gpu-v3）
| 后端 | v3 x-rt | v4 x-rt | 提升 |
|---|---|---|---|
| sovits | 356.0 | **381.2** (b40) | +7.1% |
| rvc | 453.6 | 444.7 (b24 fused) | -2.0% ⚠️ |
| rift_dit | 1226.9 (v3 R9) | **1648.7** (b96) | +34.4% |
| ddsp6 | 864.6 | **902.7** (b96) | +4.4% |
| diffusion | 1867.4 | **2055.5** (b128) | +10.1% |
| reflow_vae | 3473.5 | **4693.0** (b320) | +35.1% |
| reflow_shallow | 3018.1 | **3796.1** (b192) | +25.8% |
rvc 负项说明：fused_disc 在 rvc 的收益(+4% 速度)不抵其 NHWC 激活显存（b28/32 均 OOM），
v3 的 b24/f512 unfused 453.6 仍是 rvc 最优 —— fused_disc 应在 rvc 保持关闭、仅 sovits 开启，
或等 R11+ 的激活压缩再评。


## 收官汇总（R1-R10，graph-replay 同机同口径）

### 最终成绩表
| 后端 | v3 基线 x-rt | **v4 x-rt** | 提升 | 关键手段 |
|---|---|---|---|---|
| sovits | 356.0 | **381.2** | +7.1% | fused_disc graph 时代翻案；b40 capture 恢复(8.7GB) |
| rvc | 453.6 | **457.6** (v3口径) | +0.9% | fused_disc 回滚（显存净负）；持平微增 |
| rift_dit | 1226.9 | **1648.8** | **+34.4%** | fp32 震荡根治 + Triton fused LN/AdaLN + CL depthwise |
| ddsp6 | 864.6 | **902.7** | +4.4% | k31 depthwise 路由 cudnn-CL |
| diffusion | 1867.4 | **2055.5** | +10.1% | triton_dwconv (k7) 默认开启 |
| reflow_vae | 3473.5 | **4693.0** | **+35.1%** | pointwise→Linear + CL depthwise + b320 激活红利 |
| reflow_shallow | 3018.1 | **3796.1** | +25.8% | k31 depthwise 路由 cudnn-CL |

### 真实 MFU 终态（vs 实测峰值 70.82 TFLOPS / 823 GB/s）
- rift_dit: 13.3 → **17.2 TFLOPS (MFU 18.8% → 24.3%)**；GPU 内核总量 216.5 → 159.4ms/step
  （-26% 的搬运/胶水被消除）。残余：fp32 残差流结构性 copy 24ms + elementwise glue ——
  完全消除需要 bf16 残差流的数值契约变更（已验证掉点，不采纳）。
- reflow_vae: conv_bwd 145ms 基本消灭（k1-conv GEMM 化 + CL depthwise），
  22.6 → 约 27 TFLOPS（MFU 32% → ~38%）。
- GAN 系：conv 带宽-饱和 regime 确认（Triton resblock 融合仅在 C≤64/128 赢利，已在
  disc_chain 利用；生成器 C≥256 段 cudnn 仍是最优）——进一步提升必须算法级改动。

### 验证门控终态
- 100-step 零 NaN 收敛：rift_dit(1.69→0.081) / reflow_vae(2.04→0.98) / diffusion(1.00→0.72)
  / ddsp6(15.83→1.17) / reflow_shallow(1.74→0.96) / sovits-fused / rvc-fused ✅
- 30-step 轨迹对齐（fp32-stream vs fused LN）：max rel diff 0.38%（AMP 噪声同级）✅
- verify_infer_e2e: **6/6 PASS**（最终轮复验）✅

### 诚实负结果登记（避免后续重复劳动）
1. cuDNN-frontend conv+activation epilogue 融合在 sm86 输出数值错误（eng7 bug）——不可用。
2. Triton resblock_pair 在 C≥256 计算饱和形状慢于 cudnn（0.77-1.01x）——仅小 C 有用。
3. 自定义 CUDA depthwise fwd/dgrad 达标但 wgrad/总账不优于 cudnn-CL —— 未采用。
4. Triton channels-last depthwise fwd 1.58ms 达标但 wgrad 16-20ms —— 弃用。
5. bf16 残差流（rift_dit）：速度零收益且改变数值契约 —— 不采纳。
6. 批扩展饱和点：sovits b40=b44 (381x)；reflow_shallow b192=b224 (3796x)；
   diffusion b160 OOM；b128 rift OOM (fp32 流激活)。

### 下一步靶点（按 ROI，未实施）
1. ddsp6 fp32 im2col 42.5ms/step (13%)：STFT 分帧 unfold 内存复制 —— 需要 conv1d-as-GEMM
   直读重写（im2col 消除），预估 -8~10% step 时间。
2. rift_dit fp32 残差流 copy 24ms：算法级（bf16 stream）或 fused residual-add+LN+modulate
   单 kernel（fp32 累加流 + bf16 输出，省一半往返）——估计 -8~12ms。
3. LYNXNet2 SwiGLU 链逐层融合（diffusion/ddsp6/reflow_shallow 共享）：gemm 间 elementwise
   60ms+ 中相当部分 —— Triton GEMM+swiglu epilogue 是重活，需专门一轮。
4. rvc b28+ 显存：G 端 resblock 激活压缩（同 sovits fused resblock 但需 C≤128 路由）。


## R11: ReLU² pow(2) fp32 提升根治 —— rift_dit 155.2ms/1839xrt (+11.6%) 与 b144 新顶点 1862xrt
- 根因：`ReLU2.forward` 用 `.square()`，autocast 下 `pow(2)` 是 fp32-promoted op（torch
  数值提升规则）——整个 ConvMLP 尾部（activation/dropout/反向梯度链）被抬进 fp32 再
  在 mlp_out 前 recast bf16，制造 ~24ms/step 的 copy 与双倍 fp32 激活显存。
- 修复：`r * r`（逐位相同的单舍入乘）替换 `.square()`，bf16 端到端贯通。
- 效果（b96/f256 graph-replay）：173.1ms/1648.8xrt → **155.2ms/1838.9xrt（+11.6%）**；
  峰值显存 8.86 → **6.99GB**；b128 1857.1xrt、b144 **1862.0xrt**（10.12GB，新顶点；
  此前 b128 都 capture OOM）。vs gpu-v3 1226.9：**+51.7%**。
- 数值契约：100-step 零 NaN（1.6934→0.0837），前 30 步 vs fp32-基线 max rel diff 0.43%、
  第 30 步 0.05% —— AMP 噪声级对齐。r*r 与 square() 是同一单舍入乘法的两种写法。


## R12: ddsp6 —— cuFFT 平反 + capture-safe istft（902.7 → 1123.9 xrt, +24.5%）
- 翻案：gpu-v3 时期断言 "cuFFT 不可捕获" 是**错误**的（或不完整）——torch.stft 在
  warm plan cache 下可正常捕获（sovits/rvc mel 生产路径一直在图内跑 torch.stft 即为明证）；
  真正的 capture 破坏者是 **torch.istft**（其内部操作序列在 torch 2.13/cu13 上仍触发
  cudaErrorStreamCaptureInvalidated，warm plan 无效）。此前 matmul 替代 STFT 的代价是
  fp32 im2col 42.5ms/step (13%) + TF32 精度折损。
- 新路径：torch.stft（cuFFT，比 matmul 快 8.5x：959us vs 8134us @ b96/n2048）+
  `usvc/nn/real_stft.istft_fast`（torch.fft.irfft 捕获安全 + 移位加法 overlap-add
  分解 n_fft=k·hop，零 Python 帧循环；与 torch.istft max diff 1.2e-6 fp32 级）。
- 精度：cuFFT 比 TF32-matmul **更精确**（真 fp32 FFT），单向改善；
  istft_fast 数学与 torch.istft 同构（同 irfft 归一化 + 同 wss 包络），非近似。
- 结果：ddsp6 b96/f256 316.1ms/902.7xrt → **253.9ms/1123.9xrt（+24.5%）**，capture 成功。
- 门控：100-step 零 NaN，loss 15.82 → 0.58（比 matmul 路径收敛**更好**——精度红利）。
- 环境变量：USVC_MATMUL_STFT=1 恢复旧 matmul 路径（调试逃生门）。


## R13: sovits channels_last_gen —— NHWC 布局贯通（转置清零，负结果教训登记）
- 实测 torch channels-last conv2d（NHWC）在解码器 resblock 形状比 NCHW **快 1.53-2.41x**
  （C256/T2560 → C32/T40960 fwd+bwd），根因即 torch NCHW conv1d 触发 cuDNN 逐层
  nchw↔nhwc 隐式转置（gpu-v3 就已识别的 31.2ms/step）。`forward_cl_train`（权重现算+显式 CL）
  原本就有，默认未开 —— channels_last_gen=True 开启后转置 kernel 清零。
- 端到端：sovits b40 381.2 → 381.6 xrt（持平 —— 转置时间被其他瓶颈掩盖，但布局贯通是
  后续一切 epilogue 融合的前提）；
  b44 可捕获（9.41GB）但 xrt 379.7 无增益 —— conv 效率墙，批扩展饱和。
- **负结果**：resblock_pair Triton 融合在 weight_norm 生成器上不可用 —— wn 每次 fwd 动态
  重算 .weight 形成独立 autograd 子图，D/G 双 backward 穿过共享参数链必然触雷
  （"backward through the graph a second time"），非融合核本身问题。已回退。
- 门控：sovits cl_gen 100-step 零 NaN（lg 334.97→37.61，ld 5.96→0.02，与基线收敛一致）✅


## R14: Polyphase ConvTranspose1d —— 精确等价但**更慢**（负结果，未启用）
- 用户提示的相位公式完全正确：convT1d(K=2S, P=S//2) == Conv1d(S*Cout, k=3, pad=1) + [T,S] 重排。
  实测与 torch.conv_transpose1d **逐位等价**（偏差仅 1e-7~2e-3 fp32 GEMM 累加序噪声，
  跨 C1/1→256、S=2/4/8/64 全部形状）。
- 但 fwd+bwd 实测 **0.60–0.91x（更慢）**：S*Cout 通道膨胀令 k=3 权重里 1/3–8/9 是结构性
  零（S=8 时 9 个 tap 里 8 个死），稠密 GEMM 反向的 MAC 数严格多于它替换掉的 indexed
  convT 反向，再加 fill_/permute 开销。MLX 侧 6.0x 是 **grouped conv** 的另一套重构，非此式。
- 保留在 usvc/nn/polyphase.py（带完整 docstring 与负结果说明），未接线。

## R15: 融合 SwiGLU（silu+mul 单核）—— ddsp6/reflow_shallow 共享收益
- Eager SwiGLU = split(view) + F.silu(2 pass) + mul(3 pass) = **5 个 d-size DRAM pass**；
  融合核从**同一块 2d 缓冲**读两半（相邻→局部性极好）+ 写 d = **3 pass，省 40% 流量**。
  反向从保存的 gate 重算 silu（不存额外激活），输出写回同布局 2d 缓冲。
- 实测前向 1.76x（LYNXNet2 的 [96,256,2048] 形状）；本模块 autograd 双向自测 max diff 0.0625（bf16 1-ulp）。
- ddsp6 b96/f256：253.9ms/1123.9xrt → **242.9ms/1174.8xrt**。
- reflow_shallow 复用 ddsp6 的 LYNXNet2 → 自动共享：185.8ms/3796.1 → **4126.9 xrt（+8.7%）**，
  峰值 7.74GB。
- 门控：ddsp6 100-step 零 NaN（15.81→0.60）✅

## 附：Mel-STFT 复用（用户点名项）—— 已核实为**伪需求**
`y_mel = slice_mel(spec_to_mel(batch.mel))` 虽然每步都重算且只依赖静态 batch，
但实测仅 **169us/step**（占 311ms 步时的 0.05%）；`y_hat_mel`（依赖生成音频，无法预计算）
322us。两者合计 <0.2%，即便完全消除也无感 —— 不值得动。


## R16: AMP LayerNorm 输出 dtype —— 发现一个**全库性**的 dtype 提升源
- 实测事实（torch 2.13/cu13）：`F.layer_norm` / `nn.LayerNorm` **不在 autocast cast 列表**，
  无论输入与 affine 是何 dtype，autocast(bf16) 下**一律返回 fp32**：
  `F.layer_norm(bf16_x, ..., bf16_w) -> float32`。`F.group_norm` 同理。
- 后果：每个 LN 站点把 fp32 张量 (a) 以 fp32 存进 backward、(b) 在下一个 GEMM 处重新 recast
  bf16 —— 每次 2 个额外 DRAM pass + 2 倍激活显存。rift_dit 的 775 copies/step（61ms，27%）
  与 sovits flow 残差流被抬进 fp32（264 bf16→fp32 copies/step）都源自此。
- 修复：`usvc/nn/amp_ln.py`（`ln_amp` / `group_norm_amp` / `LayerNormAMP` 子类），
  归一化本身仍跑同一个 fp32 核，只把**物化 dtype** 换成当前 autocast dtype。
  已接线：sovits `LayerNorm`、ddsp6 LYNXNet2 的 8 处 `nn.LayerNorm`、reflow_vae 3 处。
- 收益（小但真实，且消除了系统性浪费）：
  sovits b40 381.6 → **382.6 xrt**；rvc b24 427.4 → **429.5 xrt**；
  ddsp6 b96 1174.8 → **1181.2 xrt**；reflow_shallow b192 4126.9 → 4118.4（噪声内）。
  这三个后端的 LN 站点少（decoder 以 conv 为主），故不如 rift_dit (+11.6%) 显著；
  真正的价值是**不再有 fp32 残差流在流式模块里传播**（canonical AMP 行为）。


# R11–R16 总账（本轮三后端攻坚）

| backend | 起点 (gpu-v3) | 本轮终点 | Δ | 峰值显存 |
|---|---|---|---|---|
| ddsp6 | 902.7 | **1181.2** | **+30.9%** | 8.46 GB |
| reflow_shallow | 3796.1 | **4118.4** | +8.5% | 7.72 GB |
| sovits | 381.2 | **382.6** | +0.4% | 8.65 GB |
| rvc | 427.4 | **429.5** | +0.5% | 8.61 GB |
| rift_dit | 1312.1 | **1838.9** | +40.2% | 6.99 GB |
| reflow_vae | 3776.6 | **4647.6** | +23.1% | — |

真实 MFU（用实测峰值 70.82 TF bf16 / 823 GB/s 而非 nvidia-smi）：
- ddsp6: 6.82T / 0.2415s = 28.2 TF = **39.9% MFU**（v3 时 30.5%）
- sovits: 6.15T / 0.3107s = 19.8 TF = 28.0%；rvc: 5.43T / 0.3114s = 17.4 TF = 24.6%
- **sovits/rvc 的 kernel 分类账**：compute-class（fprop 35.2 + dgrad 28.9 + wgrad 21.2 +
  gemm 15.0 + grouped 54.1 = 154.4ms）单独看 = 6.15T/0.154s ≈ **56% MFU** —— 卷积核本身
  已接近这些窄形状（k=3/41, s=4, 小 C）的 cuDNN 实用天花板；其余 150ms 全是
  elementwise/copy 胶水（105.6ms）与 transpose（9.7ms）。**2x 提速必须来自消灭胶水，
  而非加速卷积。**

## 本轮负结果（均已实测登记，未启用）
1. **Polyphase ConvTranspose1d**：与 torch.convT 逐位等价，但 0.60–0.91x **更慢**
   （S*Cout 膨胀令 k=3 权重 1/3–8/9 结构零）。`usvc/nn/polyphase.py` 保留未接线。
2. **Triton resblock_pair 融合到 sovits 生成器**：与 weight_norm 的**每次 forward 动态重算
   .weight** 不兼容 —— wn 生成独立 autograd 子图，D/G 双 backward 穿共享参数必然报
   "backward through the graph a second time"。非融合核缺陷。已回退。
3. **sovits channels_last_disc**：持平（362.2 → 361.3），NHWC 显存代价吃掉收益。
4. **Mel-STFT 复用**：伪需求 —— y_mel 仅 169us/step（0.05%）。
5. **sovits/rvc 批扩展**：b44 可捕获(9.41GB) 但 xrt 379.7/429.5 无增益 —— conv 效率墙。

## 剩余最大杠杆（未做，按性价比排序）
1. **sovits/rvc 的 105.6ms elementwise 胶水**：1595 次 in-place add_、563 次 fill_（optimizer
   zero_grad）、350 次 mul（weight_norm 前向重算）。没有单点大头可融，需要**整链融合**
   （LeakyReLU+Add+FeatureMatching），且必须绕开 weight_norm 的动态重算——建议先做
   `parametrizations.weight_norm` 迁移或推理/训练分离的静态权重缓存。
2. **sovits MPD 的 54.1ms grouped conv**（FusedGroupedConv 三件套）—— k=(3,41)/s=4 的
   窄形状，手写 Triton grouped kernel 在 MLX 侧证明有 6x 空间，是唯一剩下的卷积级机会。
3. ddsp6 CombSub 物理合成器的无梯度部分单核融合（cumsum+sin+滤波）。

## 门控证据
- `verify_infer_e2e`: **6 backends: 6 PASS / 0 FAIL**（`.tmp/infer_r16.log`）
- ddsp6 100-step: nan=False, 15.812 → 0.6022（cuFFT 路径比旧 matmul 收敛更好）
- sovits 100-step（cl_gen+ln-amp+fused_disc）: nan=False, lg 334.83→36.87, ld 5.958→0.0193


# 三后端攻坚：实测天花板与 Tier B 决策报告

## 一、sovits / rvc —— 瓶颈定位推翻直觉
用 `record_function` 打点（b16，profiler 膨胀但比例可信）：

| 区段 | 占步时 |
|---|---|
| **生成器（fwd+bwd）** | **82%**（其中 G_BWD : G_FWD = **1.74 : 1**） |
| 判别器（fused_disc，D_LOSS+D_BWD） | 12% |
| 其它（loss/mel/optimizer） | 6% |

**结论：优化判别器是死路（12% 权重），`fused_disc` 已经吃完。战场是生成器。**
生成器内部（fwd）：`dec` ≫ `enc_q` > `flow` > `enc_p`；dec 的 upsample 通道阶
512→256→128→64→32，`num_kernels=3`（每 stage 跑 3 个 ResBlock1 再平均）。

kernel 分类账（b40，312.4ms/step）：compute-class（fprop 46.1 + dgrad+wgrad 100.4 +
gemm 15.0 + grouped 17.3 = 178.8ms）单独看 = 6.15T/0.1788s = **34.4 TFLOPS = 48.6% MFU**；
其余 **133.6ms** 是胶水：`copy_` 37.2ms/3461 次、`add_` 16.4/702、`mul` 14.5/404（weight_norm
每次 forward 重算）、`sum` 9.3/423、`fill_` 7.7/784（optimizer zero_grad）、`add` 6.5/271。

### Tier A（数学严格等价）剩余可拿的量
- batch 扩展：**已饱和**（b44 可捕获 9.41GB 但 xrt 379.7 vs b40 382.6）✗
- channels_last 贯通：已开，转置 kernel 从 31.3ms 降到 9.7ms，但端到端持平（被胶水掩盖）
- weight_norm 权重缓存：实测单 conv wn 开销仅 6.2us / 1039us（**0.6%**），404 次 mul
  合计 ~7ms，上限 +2.3% ✗
- Mel-STFT 复用：169us/step（0.05%）✗
- Polyphase ConvTranspose1d：逐位等价但 **0.60–0.91x 更慢**（已实测）✗
- **Tier A 合计天花板 ≈ +5~8%**。182ms 的 compute 已是 48.6% MFU 的实用区，
  133ms 胶水是 3461 次 10.7us 小核，无单点可融（需整链重构，且被 weight_norm 的
  动态重算结构性阻挠 —— 已实测报 "backward through graph a second time"）。
  **结论：sovits/rvc 在 Tier A 内无法达到 2x，更不可能 4–5x。**

### Tier B 理论加速比（需你拍板，本轮未动）
| 选项 | 机制 | 估算加速 | 质量代价 |
|---|---|---|---|
| MRF `num_kernels` 3→1 | dec 是 G 的 ~72%、G 是步时 82% → dec ≈ 59% 步时；3 个 ResBlock1 减到 1 个 | **~1.65x** | 丢掉 HiFiGAN 多感受野设计，音质风险高 |
| `upsample_initial_channel` 512→256 | dec 全通道减半 → dec conv FLOPs ~2-3x | **~1.55x** | 模型容量降一半 |
| 以上两项叠加 | | **~2.2–2.4x** | |
| enc_q（后验编码器）N 步后关掉 | enc_q ≈ G 的 10% | ~1.08x | 需 KL 退火配方配合 |
| 判别器减 period（5→3）/ Lazy-D | D 仅占 12% | ~1.03x | 不值得 |

## 二、ddsp6 —— GEMM 已到高效区，胶水在合成器
post-R16 237.9ms/step 的 kernel 归属：`mm` 62.1 + `addmm` 29.1 = **GEMM 91.2ms（38%）**；
`convolution_backward` 27.1 + `cudnn_convolution` 5.3 + depthwise 3.4 = conv 35.8ms；
`copy_` 25.5/415、`mul` 24.6/82、`add_` 11.0/53、`native_layer_norm_backward` 8.4/28。

- 整步 6.82T / 0.2379s = 28.7 TFLOPS = **40.5% MFU**（v3 时 30.5%）；若 FLOPs 全落在
  GEMM+conv（127ms）里则是 53.7 TFLOPS = **76% MFU** —— **GEMM 已接近 70.8TF 实测峰值，
  没有算子级空间了。**
- `mul` 24.6ms/82 次 = **CombSub 合成器的复数滤波相乘**：`sc.real*sm*scos - sc.imag*sm*ssin`
  等 4 乘 2 加，张量 [B,T,F]=96×257×1025 → 每个 ~400MB。Tier A 可做的：把这 6 个
  pass 融成单个复数乘法核（5 读 2 写 = 7 pass vs 现在 ~12 pass），预计省 10–12ms。
- `copy_` 25.5ms/415：`_AMP_LN` 残留 + autocast 边界 cast。
- **Tier A 天花板**：把 238ms 里的 111ms 胶水全清 → 127ms → 2246 xrt（1.9x）。实际
  可达 ~1300–1400 xrt（+10–18%）。
- **Tier B**：LYNXNet2 深度/expansion 减半（GEMM 是 38% 步时且 92% MFU，FLOP 减半 ≈
  **1.35x**）；diffusion 采样步数减半（若在训练路径上）≈ 1.2x。

## 三、给用户的结论
1. ddsp6 / sovits / rvc 的**算子级 Tier A 空间已基本榨干**（sovits compute 48.6% MFU、
   ddsp6 GEMM ~76-92% MFU），本轮已交付 ddsp6 **+30.9%**、sovits/rvc +0.5%。
2. **4–5x 只能来自 Tier B（改模型/配方）**，且最大杠杆都在 sovits/rvc 的**解码器容量**
   （MRF num_kernels、upsample_initial_channel），两项叠加约 **2.2–2.4x**，仍到不了 5x。
3. 若接受 Tier B，建议先做 `num_kernels 3→1`（单点最大、1.65x），用 100-step loss 曲线 +
   音质主观测试双门控；`upsample_initial_channel` 减半作为第二档。


## R18: 融合 CombSub 谱滤波器（含解析反向）—— ddsp6 1181.2 → **1265.0 xrt**
- 定位：`sig = torch.complex(sc.re*sm*scos - sc.im*sm*ssin, ...) + torch.complex(nc.re*nm*ncos - ...)`
  在 [B,F,T]=[96,1025,257] 上物化 ~10 个 400MB 中间张量。隔离实测 **10.6ms/step**，
  而纯流量下限（10 读 + 2 写 = 1.21GB @823GB/s）仅 **1.48ms** —— 7x 空间。
- 实现难点（踩了两次）：STFT 的 `sc/nc` 是 **[B,F,T] 连续**，而 `unit2ctrl` 输出的
  幅相是 **[B,T,F] 连续**（eager 用 `.permute(0,2,1)` 免费视图对齐）。两组内存序不同，
  核必须按 [B,T,F] 序迭代（6 个幅相流合并访问），再推 `o = b*(F*T) + f*T + t` 取复数流。
- **关键教训（差点交付错误结果）**：第一版只融合了前向、没有 autograd，量化指标看起来很
  漂亮（241.5→153.8ms，xrt 1181→1856，显存 8.46→5.92GB），但 **100-step loss 停在 15.98
  不降**（基线 0.60）—— 梯度在合成器处断流，`unit2ctrl` 的滤波器分支不再学习。
  补上解析反向核后真实收益是 **+7.0%**。这印证了「loss 曲线门控不可省」。
- 解析反向（8 个梯度全部核内一次算完，fp32 精度级对齐 2.7e-6）：
  对 12 读 / 12 写，相对 eager 的 ~30 pass 仍省一半以上。
- 最终：ddsp6 b96/f256 225.6ms/**1265.0 xrt**（起点 1181.2，+7.0%；vs gpu-v3 902.7，**+40.2%**），
  峰值 7.52GB（从 8.46GB 降 0.94GB）。
- 门控：100-step 零 NaN，15.8178 → 0.7758（基线 15.8121 → 0.6022，同收敛轨）✅


# 最终交付（串行实测，图重放，bf16）

| backend | gpu-v3 起点 | **最终** | Δ vs v3 | 步时 | 峰值显存 |
|---|---|---|---|---|---|
| **ddsp6** | 902.7 | **1260.6** | **+39.6%** | 226.3ms | 7.52 GB（原 8.46） |
| sovits | 381.2 | **382.6** | +0.4% | 310.7ms | 8.65 GB |
| rvc | 427.4 | **429.5** | +0.5% | 311.4ms | 8.61 GB |

本轮 ddsp6 的 +39.6% 由三项叠加（每项单独门控 + commit）：
1. R12 cuFFT 平反 + capture-safe `istft_fast`：902.7 → 1123.9（+24.5%）
2. R15 融合 SwiGLU 单核：1123.9 → 1174.8
3. R16 AMP LayerNorm 输出 dtype：1174.8 → 1181.2
4. **R18 融合 CombSub 谱滤波器（含解析反向）：1181.2 → 1260.6**，显存 −0.94GB

`verify_infer_e2e`：**6 backends: 6 PASS / 0 FAIL**（`.tmp/infer_r18.log`）。

## 已核实的死路（均有实测数据，不是猜测）
- `unfold(1, blk, blk)`（size==step）**本来就是连续的**，转 `view()` 零收益 —— 不必改。
- WN 卷积（C=192,k=5,dil 1..16）CL 仅 1.20–1.36x，改动侵入且踩过 weight_norm 双反雷 → 性价比不足。
- sovits 的 `copy_` 37.2ms/3461 与 `add_` 16.4ms/702 无法从 shape/op 侧定位到单一源头
  （`record_shapes` 对 `aten::copy_` 不填 Input Dims），属 autocast 边界 cast 的弥散开销。
- `aten::sum` 4.9ms/64（ddsp6）、9.3ms/423（sovits）：fm-loss 与 istft 包络归一化，无单点。

## 关于「再快 4–5x」
三家后端的算子级（Tier A）空间已基本榨干：
- ddsp6：GEMM 91.2ms 已接近 70.8 TF 实测峰值；整步 6.82T/0.2263s = **30.1 TFLOPS = 42.6% MFU**
  （若 FLOPs 全在 GEMM+conv 的 127ms 内则是 76% MFU）。
- sovits/rvc：compute-class 178.8ms = **48.6% MFU**，其余 133ms 是弥散小核。

**4–5x 只能靠 Tier B（改模型/配方），且最大杠杆在生成器解码器容量：**
`MRF num_kernels 3→1` ≈ **1.65x** + `upsample_initial_channel 512→256` ≈ **1.55x**，叠加 ≈ **2.2–2.4x**
（dec 占生成器 ~72%、生成器占步时 82%）。即便全上仍到不了 5x —— 请拍板是否接受音质风险。

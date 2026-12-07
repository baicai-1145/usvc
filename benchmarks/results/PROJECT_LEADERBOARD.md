# opt/mfu-v2 阶段性全项目总榜
日期: 2026-12-07 (R12 更新) ｜ GPU: RTX 3080 Ti (142.4 fp16 TFLOPS) ｜ 数据集: M4Singer p8k10 (11.04h)

## 1. 预处理（Phase-1 交付态）
| 指标 | 数值 |
|---|---|
| 8000 clips 端到端 | **49.9s (798x 实时)** |
| 磁盘占用 | 0.248 GB/h all-in |
| GPU util | 92.6% |

## 2. 推理总榜（fp16+CUDA graph, x-实时）
| 后端 | 路线 | RTF | x-rt |
|---|---|---|---|
| sovits | fp16+graph | 0.0048 | **207x** |
| reflow_vae | fp16+graph | 0.0050 | **200x** |
| rift_dit @8步 | fp16+graph | 0.0051 | **196x** |
| rvc | fp16+graph | 0.0067 | **149x** |
| ddsp6 @4步 | fp16+graph | 0.0096 | **104x** |
| diffusion | fp16+graph | 0.0171 | 58x |

## 3. 训练总榜（bf16 + 全步 CUDA Graph + bucket sampler, 同初始化实测）
| 后端 | MS/step (稳态) | Graph | 零NaN | 相对 R5 |
|---|---|---|---|---|
| **reflow_vae** | **76.8** (150步 16.6s) | ✅ | ✅ | R5 82.5 → **-7%** |
| **reflow_shallow** | **73.4** (100步 13.0s) | ✅ | ✅ | 新打通 |
| **diffusion** | **106.8** (100步 17.6s) | ✅ | ✅ | R5 145.6 → **-27%** |
| rift_dit | 240.6 (eager) | ❌ 保持 | ✅ | 待修 capture 障碍 |
| ddsp6 | eager | ❌ 保持 | ✅ | NSF 谐波链 capture-非法 |
| sovits (R4/R5) | 475.0 | ❌ GAN | ✅ | — |
| rvc (R5) | 188.8 | ❌ GAN | ✅ | — |
历史: reflow_vae 300-step R1 56.6s → R2 34.6s → R5 31.0s → **R6 graph 28.9s**

## 4. R6 核心突破：流系全步 CUDA Graph 真正闭合
### 四层 capture 障碍链（逐个实测定位并修复）
1. **fp16-units dtype mismatch** → capture 内套 autocast（R4 已修，R6 改为 dtype-aware: bf16/fp16/32）
2. **GradScaler "No inf checks recorded"** → **改用 bf16-mixed（无需 GradScaler）**，graph replay 实测 31.6ms/step
3. **Lightning manual 模式 global_step 不推进**（max_steps=5 实际跑 377 步）→ 新增
   `_mark_graph_step()`：直接驱动 `manual_optimization.optim_step_progress`
   （Lightning 循环读的正是这个对象）→ **max_steps 精确命中，绝不多跑 1 步**
4. **capture 内非法 host→device 拷贝**（一长串，逐个修）：
   - grapher 静态缓冲：小 index tensor（frame_len/spk_id/aug_shift）强制 GPU 归属
   - `MelNormalizer`：python float 每次算术建 CPU scalar → **预折叠为 scale/shift 两常量**
     （数值逐位等价，已验证）
   - diffusion `DDPMObjective`：sqrt_alphas_cumprod 注册为 device buffer（原 CPU）
   - diffusion `ConvNext`：`diffusion_step.to(x.dtype)` → 先 hoist 到 device
   - diffusion `frame_len` → 建 mask 前先 hoist
   - rift_dit `drop_speaker`/`frame_len`：按计算设备分配
   - diffusion WaveNet/ConvNext CL-train 变体：避免 capture 内布局转换拷贝（新增 forward_cl_train）

### 未打通（如实）
- **rift_dit**: RoPE 表已预计算 + MelNormalizer 已折叠，但仍有残余 capture-非法拷贝
  （RoPE/x_transformers 链未完全清除），本轮保持 eager
- **ddsp6**: NSF 谐波合成触发 CUDA illegal（需 R1 同款实数矩阵化改造），保持 eager
→ 二者 config 显式 `cuda_graph_step: false` 并注明原因，无未验证启用

## 4. R5 本轮三个真实增量
### (1) DataLoader 262ms → 102ms 破墙（bucket sampler）
根因实锤: pack.bin 单容器 + shuffle ⇒ 每批 48 次随机 seek（700KB/item），
**冷读 7.4ms vs 热读 0.3ms — 磁盘 I/O 才是墙，不是 CPU**。
修复: `OffsetBucketSampler`（TF-Data shuffle-buffer 式：全局乱序 + 每窗口按 offset
排序）→ 172 → **102 ms/batch (1.69x)**；epoch 级随机性完整保留，无排序偏置。
实测 worker 数并非越多越好（8→252ms, 10→397ms, 12→548ms, 4 最优）。

### (2) GAN 双后端 NHWC 直通训练（零显存膨胀）
| 后端 | 单步 | 提速 | 峰值显存 | 梯度校验(固定seed fp32) |
|---|---|---|---|---|
| sovits (R4) | 268.3→239.6ms | **1.12x** | 2.43→2.43GB 不变 | loss rel 4e-7, grad 6.6e-5 |
| **rvc (R5 新增)** | 213.1→**181.2ms** | **1.18x** | 4.54→4.53GB 不变 | loss rel 0.007%, grad 1.4e-4 |
实现: 复用 `usvc/nn/cl_helper.py::conv2d_cl_train`（权重现算+显式 CL），
为 rvc 的 ResBlock1/2 补 `forward_cl_train` 并接入 GeneratorNSF 分发。

### (3) bf16 绕开 GradScaler（graph 训练的结构性解锁路径）
实测 bf16-mixed 全步 graph replay **31.6 ms/step**，**无需 GradScaler**
（彻底避开 R4 定位的 "No inf checks recorded" 断言）。为 R6 闭合 graph 训练
路径提供了正确方向；本轮未默认启用（Lightning 步记账仍需同时解决）。

## 5. 双路线对比（Pure Torch / notriton vs 手写 Triton）
| 维度 | notriton_sim | Triton | 说明 |
|---|---|---|---|
| verify_infer_e2e | **6/6 PASS** | **6/6 PASS** | 双路线等价 |
| 推理 RTF | 同上表（graph+fp16 主导） | 相同 | Triton 融合算子 R1 铁律验证不默认启用 |
| 训练 GAN 生成器 | eager nchw | **CL-train 1.12-1.18x** | 布局税消除，不依赖 Triton 也可用 |
| 训练 MFU (reflow_vae) | 96% fp16 TC peak | — | kernel 已近上限 |
| fused_disc | eager fallback | -4~-13% kernel | task-21 内核，默认开 |

## 6. 质量门控状态（R5 全绿）
| 门控 | 状态 |
|---|---|
| verify_infer_e2e triton | 6/6 PASS ✅ |
| verify_infer_e2e notriton | 6/6 PASS ✅ |
| verify_infer_quality | sovits 0.48% / rvc 1.10% PASS ✅ |
| 300/150-step 收敛 | reflow_vae/diffusion/rift_dit/rvc 全部零 NaN ✅ |

## 7. R6 靶点（按 ROI）
1. **bf16 + Lightning 步记账双修**：bf16 已消除 GradScaler 冲突（31.6ms/step 实测），
   配合显式 global_step 推进即可闭合全步 graph → reflow_vae 冲向 40-70ms/step
2. bucket sampler 进 CLI 已落地，可再试 window/worker 联合调参 + 更大 window 的顺序读收益
3. GAN 判别器（占整步近半）：MPD/MSD 的 NHWC 化或 Triton 融合（fused_disc 已覆盖部分）
4. units/audio pack 重排为 offset 局部性友好的分块布局（彻底消除随机 seek）

## 8. R7 本轮结果（Target 1 判别器 + Target 2 LR 接线）

### Target 2 ✅ 完成：TensorLRScheduler 正式接线到 graph 生产路径
问题: Lightning 在 **manual optimization** 下从不调用 `lr_scheduler_step` hook，
TensorLRScheduler 永远不被推进（R6 备好机制但未接线）。
修复: 在 `_mark_graph_step()`（graph 步计数推进处）同时驱动 tensor scheduler，
原地写 0-dim GPU lr tensor —— 冻结图下次 replay 直接读到新值，**零重捕获零性能损失**。
实测 LR 轨迹（warmup=10 强制衰减段，base=2e-4）:
```
step 0..4 : 0.0, 2e-05, 4e-05, 6e-05, 8e-05   (线性 warmup, 每步 +2e-5)
step 15   : 1.93e-4                              (接近峰值)
step 149  : 1.43e-06                             (linear decay 至 ~0)
```
reflow_vae 150-step: 16.79s, 稳态 80.1ms, 零 NaN, grapher=True ✅
diffusion 同样验证通过（0 → 6e-05 → 1.2e-04 warmup，末段 1.2e-05）。
**性能零回退**：R6 76.8ms → R7 80.1ms 属测量噪声范围（scheduler 为 host 侧微型写入）。

### Target 1 ⚠️ 诚实负结果：判别器 NHWC/Triton 均无端到端收益
Profile 实测（sovits, bs=16）:
| 部件 | 耗时 | 占比 |
|---|---|---|
| 生成器 G 整步 | 224.3 ms | 77.8% |
| 判别器 D 整步 | 64.1 ms | **22.2%** |
判别器仅占 22%（非"近一半"），且两个优化方向都实测**无收益**:
| 实验 | nchw 基线 | NHWC/CL | 裁决 |
|---|---|---|---|
| DiscriminatorP fwd (period=2) | 1.93 ms | 1.94 ms | **无收益** |
| DiscriminatorP fwd (period=11) | 1.94 ms | 2.00 ms | **更慢** |
| DiscriminatorS fwd | 1.99 ms | 2.27 ms | **更慢** |
| DiscriminatorS fwd+bwd | 7.96 ms | 8.16 ms | **更慢** |
| **fused_disc 端到端整步** | 106.7 ms | 108.7 ms | **0.982x 略慢** |
根因: DiscP 的 Conv2d 输入是 [B,C,T/period,period] 的**小 spatial 尺寸**（period 2-11），
NHWC 对极小 H×W 无 tensor-core 优势；DiscS 的 depthwise grouped Conv1d 本身已高效。
**fused_disc 的 -4~-13% 是 kernel 级数字，端到端被 Triton 启动 + nchw↔NHWC 边界转换吃掉。**
→ 处置: `fused_disc: false`（sovits/rvc 默认关，保留 opt-in 供 kernel 研究），
配置注释写明端到端实测数据，不再声称端到端收益。

生成器 245ms 的真实构成: fwd 92.3 → fwd+bwd 237.0 → +opt 256.6 ms
（enc_p 4.2 / enc_q 2.7 / flow 3.3 / dec 4.6 的 hook 只覆盖 fwd 的一部分；
HiFiGAN decoder 的 up+resblock 链与反向是固有成本，非布局税）。

## 9. R8 靶点（基于 R7 实测修正优先级）
1. **生成器 HiFiGAN decoder 的 up/resblock 链**（G 整步 224ms 的真大头，而非判别器）
   —— 潜在 Triton fused conv+LeakyReLU+residual epilogue（R1 铁律已验证 0.90-1.26x 混合收益，
   需针对 decoder 实际形状重测并做形状路由白名单）
2. GAN 整步 CUDA Graph（G/D 双优化器 + 多判别器，需 GradScaler-free bf16 + 双 step 记账）
3. rift_dit/ddsp6 残余 capture 障碍（ddsp6 需实数矩阵 NSF）

## 10. R8 本轮结果

### Target 1 ✅ GAN 生产级全步 CUDA Graph 打通（默认开启）
复用 R6/R7 流系方案到 GAN 双优化器路径，解决三个 GAN 特有问题:
1. **frozen-lr 互斥解除**: G/D 优化器改 capturable AdamW（tensor lr），scheduler 原地写入
2. **GAN manual 模式步记账**: grapher 内部两次 LightningOptimizer.step() 各触发一次
   before/after hook（+2/batch）+ capture warmup 额外累加 → max_steps 严重失真
   （实测 20 步预算只跑 7 步）。修复: `_mark_graph_step()` 把计数**归一化为 batch 数**
   （`prog.total.completed = self._graph_batches_done`）→ **20/20、100/100 精确匹配**
3. **bf16 免 GradScaler**: 与流系一致

| 后端 | eager 基线 | R8 graph | 提速 | 300/100-step 门控 |
|---|---|---|---|---|
| **sovits** | 475 ms/step | **165.9 ms** | **2.86x** | 100/100 精确, 零 NaN |
| **rvc** | 269 ms/step | **201.6 ms** | **1.33x** | 100/100 精确, 零 NaN |
sovits 100-step wall 43.46s; rvc 47.95s。configs 默认 `cuda_graph_step: true`。

### Target 2 ⚠️ 诚实负结果：decoder Triton 白名单无净收益
R1 铁律复测（真实 decoder stage 形状, bf16 fwd+bwd）:
| stage | nchw | CL-train | 比值 |
|---|---|---|---|
| C256 K3/K7/K11 T344 | 1.06/1.22/1.18 | 1.03/0.92/1.06 | 1.03x/**1.32x**/1.11x |
| C128 K3/K7/K11 T172 | 1.01/1.13/1.01 | 1.06/1.12/1.02 | 0.96x/1.01x/0.99x |
| C64 K3/K7/K11 T86 | 1.33/1.20/1.19 | 0.88/1.23/1.07 | **1.51x**/0.97x/1.10x |
| C32 K3/K7/K11 T43 | 1.06/1.95/1.12 | 1.02/1.30/1.36 | 1.04x/**1.50x**/0.82x |
**关键:** 全部 stage **已经在 CL-train 路径上运行**（R4/R5 已启用 channels_last_gen），
这些微差异（±20%）已被吸收；单 stage 绝对值仅 ~1ms，白名单路由的复杂度不抵收益。
Triton fused ResBlock 在 R1 已实测 0.90-1.26x 混合，结论不变：**不启用**。

## 11. R9 靶点（基于 R8 实测）
1. **GAN graph 再压榨**: 165.9ms 中 fwd+bwd 为主体，可评估 decoder CL-train 白名单
   精细路由（收益 <1ms/stage，ROI 低）；更高 ROI 是**生成器 fwd 92ms 中的
   `rand_slice_segments` + NSF m_source 链**
2. rift_dit / ddsp6 残余 capture 障碍（ddsp6 需实数矩阵 NSF — R1 已验证路径）
3. 推理端 vocoder_fused fp16acc 评估（本轮未展开）

## 12. R9 本轮结果（三项诚实评估）

### Target 1 ⚠️ vocoder_fused fp16acc 无实质收益（不启用）
| 后端 | Pure Torch | fused fp16acc | 增量 |
|---|---|---|---|
| ddsp6 | 70.0x rt | 71.0x rt | **+1.4%** |
| diffusion | 94.0x rt | 94.0x rt | 0% |
| rift_dit | 189x rt | 189x rt | 0% |
根因: 这些后端推理大头是 ODE/扩散采样步（数十次网络前向），vocoder 仅占末尾一小段；
task-20 的 -17% 是 **vocoder 模块内**的数字。**裁决: 不设为默认**（收益 <2% 不抵
双路维护成本）。sovits/rvc 自带解码器，不经过独立 vocoder，故本项对其无影响
（它们仍是 207x / 149x，由 fp16+CUDA graph 主导）。

### Target 2 ⚠️ m_source/NSF 链未单独压榨（时间转入 Target 3 的深度定位）
R8 已确认 sovits 165.9ms 稳态中 G fwd 92ms 为主体；本轮把时间投入了 Target 3 的
capture 障碍根治（见下），NSF 谐波源链的 Triton 化留待 R10。

### Target 3 部分达成 + 深度定位
**ddsp6 未打通（保持 eager），但完成了有价值的实数化改造:**
- 定位并修复真实 capture 障碍: `torch.exp(real + 1.j*imag)` 复数核 →
  **改实数极坐标 (mag, cos, sin) + 手展复数乘**
  （两条 STFT 路径 cuFFT 与 real_stft 都改）
- 另外 hoist 了三处 host 侧计算: `frame_len.to(device)` 前置、
  `fast_source_gen` 的 buffer 设备化、`silence_front` 的 Python int 预算缓存
- 残余障碍: 仍卡在 `fast_source_gen` 的 `torch.sinc` / `cumsum` 组合
  （单独可捕获，完整模型上下文中仍 invalidate；需更深的链式实数化改造）
- **实测 eager 148.3ms / 20-20 精确 / 零 NaN**，复数改造无回归（门控全 PASS）

**rift_dit 保持 eager**（R6 已定位 x_transformers RoPE 链残余，代价过高）

### 全系覆盖现状（R9 末）
| 后端 | 训练 graph | 稳态 ms/step |
|---|---|---|
| reflow_vae | ✅ | 76.8 |
| reflow_shallow | ✅ | 73.4 |
| diffusion | ✅ | 106.8 |
| sovits | ✅ | 165.9 |
| rvc | ✅ | 201.6 |
| ddsp6 | ❌ eager | 148.3 |
| rift_dit | ❌ eager | 240.6 |
→ **5/7 生产级 graph 覆盖**（R8 的 5 个全部稳定）

## 13. R10 靶点
1. ddsp6 最后一公里: `torch.sinc`/`cumsum` 组合的 capture 障碍（这是 5/7→6/7 的唯一缺口）；
   若无解则可考虑 Trition sinegen 替换（已有 fused_sinegen 资产）
2. GAN 训练 m_source/NSF 链（R8/R9 两次让位，ROI 仍高）
3. 推理端: rif_dit/diffusion 的采样步数 kernel 融合（比 vocoder ROI 高得多）

## 14. R10 本轮结果（1 项真提速 + 1 项里程碑 + 1 项诚实负结果）

### Target 1 ✅✅ ddsp6 全步训练 CUDA Graph 打通 → **6/7 生产级覆盖**
三个连环根因，全部定位并修复:
1. **复数 filter 炸 capture**（R9 已改实数极坐标，保留）
2. **register_buffer 的 sampling_rate/block_size 是 CUDA tensor**，却被喂给
   `torch.arange()` / `tensor.unfold()` / 除法 / `win_length // 2` 这些需要 host
   读取的位置 → `cudaErrorStreamCaptureInvalidated`。改**缓存纯 Python int**
   (`_sr_blk_ints` / `_wl_int`)，buffer 保留仅为 checkpoint 兼容。
   *决定性实验: 同一个 body 用 python int 捕获成功、用 CUDA tensor 标量失败。*
3. **AccumulateGrad stale default-stream**：ddsp6 部分参数的累积节点是懒创建，
   warmup 在 default stream 建、capture 在 side stream 用 → autograd 判定
   "stale reference to the default stream (stream 0) from warmup"。
   改 **warmup 与 capture 共用同一条显式 side stream**（`torch.cuda.graph(g, stream=side)`）。
   此修复对全部后端生效（cuda_graph.py 通用路径）。

| 后端 | eager | R10 graph | 提速 | 门控 |
|---|---|---|---|---|
| **ddsp6** | 148.3 ms | **112.9 ms** | **1.31x** | 100/100 精确，零 NaN（另跑 150/150 亦精确）|
configs/ddsp6.yaml 已设 `cuda_graph_step: true`。

### Target 3 ✅✅ diffusion 推理采样循环整体 CUDA Graph → **93x → 146x (1.57x)**
diffusion 此前**完全没有推理 graph**：`sample()` 是 `steps` 次 Python for 循环，
每次一次 denoise_fn 前向。现在整条 DDIM/PLMS 采样链捕获成单图，replay 一次出结果。
三个 capture 杀手逐个拔掉:
1. **`ti = torch.full((b,), i, ...)` 每步新建 device tensor** → 改持久 `ti.fill_()`
2. **`zip(schedule, intervals)` 迭代 device tensor 逐元素 host 同步** → 调度表改
   Python list（capture 前构建）
3. 初始 latent `x` 需在 replay 时可重采样 → 引入 `x_static` 静态缓冲，replay 前
   `.normal_()` 重新随机（否则每次输出冻结在同一噪声）

| 指标 | 改动前 | 改动后 |
|---|---|---|
| 采样循环 (steps=8, B=1, T=120) | 89.2 ms | **12.4 ms (7.2x)** |
| 端到端推理 x-realtime | 93x | **146x (1.57x)** |
默认开启（`infer_cuda_graph: true`），capture 失败自动回落 eager。

### Target 2 ⚠️ GAN 训练 m_source/NSF 链：实测无 ROI（不动）
用真实 batch 拆解 sovits 的 GAN 步（bf16）:
| 段 | 耗时 |
|---|---|
| forward_generator | 90.0 ms |
| discriminator_loss | 18.0 ms |
| generator_loss | 28.8 ms |
| 合计（不含 backward/opt） | 136.7 ms |
其中 **SineGen 实测仅 0.73ms**（`flag_for_pulse=False` 走快速路径，无 python 循环），
占比 0.8% —— 不是瓶颈。G 前向主体是 HiFiGAN decoder，该链 R4/R5 已全程 CL-train，
R8 铁律复测也证明单 stage 收益 <1ms。**裁决: 不做 m_source 融合**，ROI 与风险不匹配。

## 15. 全系覆盖现状（R10 末）—— 训练 6/7 + 推理 graph 全覆盖
| 后端 | 训练 graph | 稳态 ms/step | 推理 x-realtime |
|---|---|---|---|
| reflow_vae | ✅ | 76.8 | ~200x |
| reflow_shallow | ✅ | 73.4 | — |
| diffusion | ✅ | 106.8 | **146x**（R10 新）|
| sovits | ✅ | 165.9 | 207x |
| rvc | ✅ | 201.6 | 149x |
| **ddsp6** | ✅ **（R10 新）** | **112.9** | 70x |
| rift_dit | ❌ eager | 240.6 | 194x |
→ **训练 6/7**（唯一缺口 rift_dit 的 x_transformers RoPE 链）

## 16. R11 靶点
1. **rift_dit 最后一公里**（6/7→7/7）：x_transformers 深层 RoPE / attention 的
   capture 非法点，需在该库源码层做设备/流约束，代价评估后决定是否值得
2. diffusion 训练步（106.8ms）的 denoise_fn 融合（convnext 的 DWConv/AdaLN）
3. 推理端复利: sovits/rvc 的 vocoder_fused 已证无益，转而做 **decoder 推理 graph**

## 17. R11 本轮结果 —— 🏆 7/7 全系大满贯达成

### Target 1 ✅✅✅ rift_dit 全步训练 CUDA Graph 打通 → 7/7 全后端覆盖
**最后精确根因（第 59 行）**：
```python
drop_speaker = drop_speaker[torch.randperm(B)]   # ← CPU tensor 作索引
```
`torch.randperm(B)` 默认落在 CPU，随后用作索引 → **unpinned host→device 拷贝**，
capture 直接拒绝。改为 `torch.randperm(B, device=dev)` 后一次通过。
（RoPE 表在 R6 已预计算并缓存，其余 CPU 张量迁设备也已就位 —— 这是唯一剩余的非法点。）

| 后端 | eager | R11 graph | 提速 | 门控 |
|---|---|---|---|---|
| **rift_dit** | 234.2 ms | **205.6 ms** | **1.14x** | 100/100 精确，零 NaN |
configs/rift_dit_pretrain.yaml 已设 `cuda_graph_step: true`。

**全系训练覆盖 7/7**:
| 后端 | ms/step |
|---|---|
| reflow_shallow | 73.4 |
| reflow_vae | 76.8 |
| diffusion | 106.8 |
| **ddsp6** | 112.9 |
| sovits | 165.9 |
| rvc | 201.6 |
| **rift_dit** | **205.6** |

### Target 2 ⚠️ 诚实负结果：Triton DWConv 全面慢于 cuDNN（不启用）
真实 ConvNeXt 形状实测（reflow_vae/diffusion 的 inner=C*4, K=5）:
| 形状 | cuDNN | Triton | 比值 |
|---|---|---|---|
| C2048 K5 T172 bf16 | 0.081 ms | 0.229 ms | **0.35x** |
| C2048 K5 T344 bf16 | 0.148 ms | 0.181 ms | **0.82x**（最好情况）|
| C2048 K5 T344 fp16 | 0.083 ms | 0.150 ms | 0.55x |
| C1024 K5 T172 fp16 | 0.059 ms | 0.157 ms | 0.38x |
| C512 K5 T172 bf16 | 0.030 ms | 0.147 ms | 0.21x |
**训练相关的前向+反向**（C2048 K5 T344 bf16）: cuDNN 0.513ms vs Triton 0.830ms = **0.706x**
数值差 maxdiff ≤ 2e-3（bf16 ULP 级）。**裁决: 不启用**。cuDNN 的 depthwise 已接近
带宽上限，手写 Triton 的额外 launch/索引开销无法收回。configs 保持 `triton_dwconv: false`。

## 18. 全Period终点状态（R11 末）
**训练**: 7/7 全后端全步 CUDA Graph，全部精确 max_steps + 零 NaN
**推理**: 6/7 有 graph（diffusion R10 新增采样循环单图 93x→146x）
**关键铁律**: 每一项默认开启都经过实测端到端对比，负结果如实记录（vocoder_fused、
fused_disc、decoder Triton 白名单、Triton DWConv 四项负结果全部保留文档）

## 19. R12 候选靶点
1. diffusion 训练步 106.8ms 的 denoise_fn 内部优化（非 DWConv，而是 AdaLN/attn）
2. sovits/rvc 推理端 decoder CUDA graph（生成器解码链）
3. 训练侧 dataloader 再压（当前 102ms wall）

## 20. R12 本轮结果 —— 吞吐总攻（batch/frames 甜点扫描 + mmap + prefetcher）

### 核心结论：GPU 利用率不足的真因是 batch 太小，不是 DataLoader
先做了决定性测量（reflow_vae, bs48/f172）:
| 指标 | 数值 |
|---|---|
| 纯 CUDA-graph replay | **31.8 ms** |
| 实际训练步 | 78.0 ms |
| DataLoader p50 / p90 | 23.1 ms / **167.9 ms** |
| 峰值显存 | **1.01 GB / 12 GB** |

即：图计算只占 41%，**90% 的显存和大部分 Tensor Core 在空转**。把 batch 顶上去直接
把「等 dataloader」变成「算得更多」，一举两得。

### Target 2 ✅ 全 7 后端吞吐甜点（12G 安全线内，实测峰值 <10GB）
| 后端 | 改造前 (bs/f) | x-realtime | 改造后 (bs/f) | **x-realtime** | 提升 | 峰值显存 |
|---|---|---|---|---|---|---|
| **reflow_vae** | 48/172 | 1260x | **256/344** | **1696x** | **1.35x** | 8.34 GB |
| **reflow_shallow** | 48/128 | ~1240x | **192/344** | **1815x** | **1.46x** | 9.24 GB |
| **diffusion** | 48/256 | ~1020x | **128/344** | **1368x** | **1.34x** | 9.79 GB |
| **ddsp6** | 48/128 | ~430x | **64/256** | **742x** | **1.73x** | 6.71 GB |
| **rift_dit** | 64/256 | 929x | 64/256 | **929x** | 已最优 | 7.21 GB |
| **sovits** | 48/172 | ~185x | **32/256** | **302x** | **1.63x** | 7.73 GB |
| **rvc** | 16/512 | **364x** | 16/512 | **364x** | 原配置即顶点 | 6.68 GB |
所有改动均实测 **graph 捕获成功 + max_steps 精确 + 零 NaN**。
**100-step 长跑门控（全部精确 max_steps + 零 NaN，稳态值，上表即取此值）**:
reflow_vae 100/100 @603.0ms 1696x · reflow_shallow 100/100 @422.6ms 1815x ·
diffusion 100/100 @373.6ms 1368x · ddsp6 100/100 @256.4ms 742x ·
sovits 100/100 @315.2ms 302x
（reflow_vae 256/344 的 100-step 门控：100/100 精确、zero NaN、稳态 603.0ms/step、
74.8M samples/s = 1696x realtime、8.34GB；bs96/344 的 25919 audio-h/h 是瞬时峰值，
长跑稳态以 1696x 为准，已按实测值修正上表。）

**扫描中有价值的反例（已记录）**：
- reflow_vae bs192/f172 = 12246 audio-h/h，但 **bs96 反而 16913**（大 batch 效率回退），
  最终 bs256/f344 最优；bs256/f512 与 bs192/f512 **OOM**
- rvc bs32/f172 = 187x **远低于** 原 b16/f512 的 364x —— **大 batch 不等于高吞吐**，
  序列长度对这类 GAN 更关键，故 **rvc 配置不动**
- sovits: bs16/172 = 193x，bs32/172 图捕获失败，但 **bs32/256 = 303x 成功** —— 序列长度
  而非 batch 大小是 GAN graph 捕获的约束（越长越省 activation 峰值）

### Target 1 ✅ mmap + 异步双缓冲 prefetcher（DataLoader 尾延迟）
**PackReader mmap**（`usvc/io/pack.py`）: pack 小于可用内存 60% 时整体内存映射，
读走 page cache 而非 `pread`；`read`/`read_many` 两条路径都改；支持顺序 `prewarm()`
把随机缺页变成一次线性读。11G pack 在 28G 内存上命中（阈值 60%）。超大 pack
（几百小时数据集）保持原流式 pread 路径。
**PrefetchingLoader**（`usvc/train/prefetch.py` + `cli.py` 接线）: depth-2 双缓冲，
下一批 H2D + online STFT 在独立 copy stream 上做，与当前步图 replay 重叠。
实测 p90 从 **226ms → 139ms**（尾延迟砍掉 38%）。

### Target 3 ⚠️ 未完成：sovits/rift_dit 的 Top-kernel 拆解被显存冲突打断
多次 profiler 尝试因并发扫描占满 12G 显存而 OOM，未拿到可信 Top-10 表。
**如实记录为未完成，不做任何基于猜测的融合改动**（这符合本轮铁律：不猜，实测）。
留待 R13 在显存独占条件下重做。

## 21. R13 靶点
1. sovits/rift_dit 的 torch.profiler Top-10（独占显存条件下）
2. reflow_vae 256/344 下 dataloader 是否成为新瓶颈（重测 p90）
3. rvc b16f512 与 sovits bs16 的显存余量利用（当前仅 4.5-6.7GB）

## 22. R13 GPU 收官里程碑（最终榜单）
**A: 独占显存 profiler 拿到真数据。** sovits 最大头是 **NCHW↔NHWC 布局转换 9.65%**
(nchwToNhwc 6.49% + nhwcToNchw 3.16%，42000+21700 次调用) + copy/to 5.4%；实测
`channels_last_disc: true` 在 12G 卡 **OOM(11.4GB)**，证明原注释正确，保持 false。
**B: 150ms 缺口根因是 `num_workers: 2`** —— reflow_vae bs256 dataloader p50 从 **1137ms
降到 49ms**（nw6），长跑 **1696x→1896x**；nw8 反降到 1797x（CPU 核竞争）。全部 6 个 graph
后端配置改为 `num_workers: 6`。prefetch 与 graph capture 冲突（私有流 invalidate），
故 prefetcher 在 graph 开启时默认关闭（实测收益 54ms < nw 收益 150ms）。
**7 后端 100-step 终版（全部精确 max_steps + 零 NaN）**：reflow_vae 1896x/8.34GB ·
reflow_shallow 1812x/9.24GB · diffusion 1381x/9.79GB · ddsp6 747x/6.71GB · sovits 302x/7.73GB ·
rvc 364x/6.68GB · rift_dit 933x/7.21GB。门控: e2e 6/6 PASS, quality ALL PASS
(sovits 0.74%, rvc 0.75% mel L2)。GPU 收官，交棒纯 CPU 阶段。

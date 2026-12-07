# opt/mfu-v2 阶段性全项目总榜
日期: 2026-12-07 (R5 更新) ｜ GPU: RTX 3080 Ti (142.4 fp16 TFLOPS) ｜ 数据集: M4Singer p8k10 (11.04h)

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

## 3. 训练总榜（300/150-step 同初始化实测 wall）
| 后端 | 步数 | wall | ms/step | 稳态 ms | 零NaN |
|---|---|---|---|---|---|
| **reflow_vae** | 300 | **31.0s** | **103.3** | **82.5** | ✅ |
| diffusion | 150 | 29.0s | 193.6 | 145.6 | ✅ |
| rift_dit | 150 | 43.2s | 288.0 | 240.6 | ✅ |
| rvc | 150 | 40.3s | 268.8 | 188.8 | ✅ |
| sovits (R4) | 300 | 95.8s | 319.4 | 475.0 | ✅ |
历史对照: reflow_vae 300-step R1 56.6s → R2 34.6s → **R5 31.0s**（累计 1.83x）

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

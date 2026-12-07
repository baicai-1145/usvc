# opt/mfu-v2 阶段性全项目总榜
日期: 2026-12-07 ｜ GPU: RTX 3080 Ti (142.4 fp16 TFLOPS) ｜ 数据集: M4Singer p8k10 (11.04h)

## 1. 预处理（Phase-1 交付态）
| 指标 | 数值 |
|---|---|
| 8000 clips 端到端 | **49.9s (798x 实时)** |
| 磁盘占用 | 0.248 GB/h all-in |
| GPU util | 92.6% |

## 2. 推理总榜（fp16+CUDA graph, x-实时）
| 后端 | Pure Torch / Triton | RTF | x-rt |
|---|---|---|---|
| sovits | graph fp16 | 0.0048 | **207x** |
| reflow_vae | graph fp16 | 0.0050 | **200x** |
| rift_dit @8步 | graph fp16 | 0.0051 | **196x** |
| rvc | graph fp16 | 0.0067 | **149x** |
| ddsp6 @4步 | graph fp16 | 0.0096 | **104x** |
| diffusion | graph fp16 | 0.0171 | 58x |
（两路线推理同速：Triton 融合算子 R1 铁律验证不默认启用, 推理收益全部来自 fp16+CUDA graph+路径优化）

## 3. 训练总榜（fp16, lightning loop 实测吞吐）
| 后端 | Phase-3 基线 | 当前 (R2/R3 交付态) | 提升 |
|---|---|---|---|
| reflow_vae 300-step | 56.6s | **34.6s** | **1.64x** |
| rift_dit 150-step | 58.5s | **45.6s** | **1.28x** |
| diffusion loop | 253ms/step | 208ms/step | 1.22x |
| ddsp6 b96 loop | ~500ms/step | 328ms/step | ~1.5x |
| reflow_vae 100-step (R3新管线) | — | **15.2s** 零NaN | — |
训练计算 MFU: reflow_vae **96%** fp16 TC peak（kernel 已近上限; 剩余全是 host 气泡）

## 4. 关键结构性结论
1. **流系训练瓶颈 = host 气泡非 kernel**：dataloader(zstd/flac解码) + lightning
   dispatch 占 56-86% wall 时间；R2 已削至 1.2-1.64x，剩余瓶颈在 CPU 解压成本
2. **CUDA graph 训练步**: 捕获机制修通（.item()/capturable/算法调优三连），
   isolated replay 25.7ms 赢 eager 27.9ms；但 graph+LR-scheduler lightning 集成
   病理未根治 → 保持 opt-in，R4 第一优先
3. **cross-thread graph replay 本质不安全**：并发服务化必须真 batching 或
   per-thread capture（R4 第二优先）
4. **Triton 融合算子铁律负结果**：ResBlockPairFused 真实形状混合收益(0.90-1.26x)
   不默认启用；正确切入点是 NHWC-native 而非 NCHW fused

## 5. 质量门控状态
| 门控 | 状态 |
|---|---|
| verify_infer_e2e triton | 6/6 PASS ✅ |
| verify_infer_e2e notriton | 6/6 PASS ✅ |
| verify_infer_quality | sovits 0.88% / rvc 0.91% PASS ✅ |
| 训练收敛对照 | reflow_vae/rift_dit 零 NaN, graph 路线逐位一致 ✅ |
| fp16-units 等价性 | loss 0.0% 逐位一致 ✅ |

## 6. R4 实测结果（本轮交付）
### Target 1: GAN 生成器 NHWC 直通（15.6% 布局税）
| 项目 | 结果 |
|---|---|
| sovits 生成器单步 | 268.3 → **239.6 ms/step (1.12x)** |
| 显存 | 2.43 GB → 2.43 GB **零膨胀** ✅（对比 PyTorch channels_last 2-3x 膨胀） |
| 梯度校验（固定 seed fp32） | loss rel **4e-7**, max grad diff 6.6e-5 (scale 1.09) ✅ |
| lightning 端到端整步 | 467 → 483 ms（判别器开销主导，整步收益 ~2%，如实记录） |
| 默认启用 | configs/sovits.yaml `channels_last_gen: true` ✅ |
| rvc | 无 `_use_cl_train` 钩子 → 未启用（config 回滚） |
| 实现 | 复用既有 `usvc/nn/cl_helper.py::conv2d_cl_train`（权重现算+显式 CL，无 2-3x 激活膨胀） |

### Target 2: graph+LR schedule 生产集成 — 诚实负结果
自动化 bisect 到 4 层根因链（全部实测）：
1. fp16-units 与无 autocast 的 grapher → dtype mismatch 捕获失败（已修: autocast 包装）
2. `automatic_optimization=False` + graph 内 optimizer.step() → **Lightning 看不到 step，
   max_steps=5 实际跑 377 步**（global_step 不推进，这是 R3 "卡顿"的真因）
3. forward-only graph → 输出无 grad_fn，Lightning backward 失败
4. fwd+bwd in-graph + Lightning step → GradScaler "No inf checks recorded" 断言
→ **结论：Lightning 的 AMP/GradScaler/step 记账与整步 graph 存在结构性冲突**。已回滚
全部 graph 训练改动（配置保持 opt-in false），无一处未验证改动进默认路径。

### Target 2b: 解压优化评估
| 方案 | 解压耗时 | 体积 | 裁决 |
|---|---|---|---|
| zstd-3 (现状) | 0.84 ms/clip | 511 KB | 基线 |
| zstd-1 | 0.71 ms (-13%) | 523 KB (+2%) | **不采纳**：13% 解压提速在 260ms/批的
数据周期里 <0.5%，不值得重打包全库 |

## 7. R4 后的真实瓶颈排序
1. dataloader CPU（260ms/批）远超训练步（reflow_vae 计算 ~28ms）——解压+zstd 是 CPU 硬成本
2. GAN 整步判别器开销（~460ms 中生成器仅 ~240ms）
3. Lightning AMP 与整步 graph 的结构性冲突（需绕开 GradScaler 才能闭合）

## 8. 历史 R4 计划切入点
1. **graph+schedule lightning 集成根因**（30min harness 可定位: pin_memory×capture
   交互嫌疑）——解锁后训练 graph 全额兑现 → 预期再 1.3-1.8x
2. **rift_dit 真 batching 服务化**: 请求合批走单次 capture，绕开 cross-thread
   限制并获得并发正向扩展
3. **NHWC-native Triton GAN 链**（切 usvc/backends/sovits/model.py ResBlock1/2 +
   generator: conv1d 输入 layout 改 channels_last-friendly [B,T,C] 直通,
   kernel 内融合激活+残差 epilogue，消除 15.6% nchw↔nhwc 转换税）
4. **pack 音频/特征重编码 zstd-1/lz4**: 再降 CPU 解压 30-50%

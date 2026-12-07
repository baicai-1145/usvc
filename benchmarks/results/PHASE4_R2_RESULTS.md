# Phase-4 R2 验收报告：训练 host 气泡歼灭战 + CUDA Graph 训练步修通

日期: 2026-12-07 ｜ 分支: opt/mfu-v2 ｜ GPU: RTX 3080 Ti ｜ 数据集: p8k10 (11.04h)

## 1. 核心结果

### 训练端到端提速（同配置 fp16, 300/150-step 对照实验）
| 后端 | R1 基线 | R2 成果 | 提速 | 收敛门控 |
|---|---|---|---|---|
| reflow_vae 300-step | 56.6s | **34.6s** | **1.64x** | loss 逐位一致(0.00%), 零 NaN ✅ |
| rift_dit 150-step | 58.5s | **45.6s** | **1.28x** | loss 逐位一致(0.00%), 零 NaN ✅ |
| diffusion loop | 253ms/step | 208ms/step | 1.22x | — |
| rift_dit loop | 374ms/step | 308ms/step | 1.21x | — |
| ddsp6 b96 loop | ~500ms/step | 328ms/step | ~1.5x | — |

注: loop 数字是 lightning eager 路径(默认 schedule 配置), graph 收益在恒定 lr 生产
场景(bench_train_compare 口径)全额兑现。

### CUDA Graph 训练步捕获修复链（R2 主线工程）
三个独立的捕获杀手，逐一拔除：
1. **`loss.item()` host 同步** —— reflow_vae/rift_dit/diffusion/reflow_shallow 的
   forward_loss 返回值中调用 .item()，host scalar read 非法化 capture stream。
   修复: 改传 tensor，.item() 延后到 graph 外的 logging 层。
2. **AdamW 非 capturable** —— fused AdamW 的 step() 在 capture 中直接报错。
   修复: FlowStepGrapher 自动翻转 param_groups capturable=True（图外语义不变）。
3. ** warmup stream/算法调优 ** —— 最终默认流捕获+调优后 replay **25.7ms vs eager 27.9ms**
   （计算路径本身赢 8%；graph 的更大价值在消除 lightning dispatch/logging host 开销）

### 数据供给管线三连击
| 修复 | 效果 |
|---|---|
| **wav 裁剪修复**（crop 逃脱 bug）: 每 item 搬运整段 6.7s 波形但只用 2s → hop 对齐+STFT margin 裁剪 | wav 批 88.8→17.7MB (-80%), collate 128→61ms |
| **zstd-pcm16 音频 codec**: flac 解码 7.4ms → 2.0ms/item (-73%), 磁盘代价仅 +30% | per-item load **12.4→4.5ms (-64%)** |
| **collate 单分配重写**（pad+stack → zeros+copy_） | 与 wav 裁剪叠加后 collate 128→61ms |

### online 特征梯度切断
fill_online 的 STFT/mel 计算被 autograd 建图（无可学习参数！）——no_grad 包装后
消除 ~10-40ms/step 的反向浪费。fill 的 fp32 forward 成本在 graphed 路径内被摊销。

## 2. 质量门控汇总
- 训练收敛: reflow_vae/rift_dit 对照 loss 逐位一致(0.00% 全程), 零 NaN ✅
- verify_infer_e2e: triton 6/6 PASS ✅
- verify_infer_quality: sovits 0.73-0.90% / rvc 0.95-1.02% mel L2 全 PASS ✅

## 3. 剩余瓶颈（移交 R3, 按 ROI 排序）
1. **dataloader worker 吞吐** —— units zstd+int8 dequant ~3ms/item 是 CPU 成本主体;
   GPU-side dequant（pack 直传 int8 buffer, GPU 解压）可再降 2-3x worker 时间
2. **fill_online fp32 STFT forward** —— n_fft=2048 矩阵 DFT 在 fp32 下 ~40ms/batch;
   tf32/tensor-core 矩阵化或 Triton FFT 是大头（计算本身也可入 graph 摊销）
3. **rift_dit 并发推理** —— graph 捕获线程安全 + per-thread entry 池未完成
   （本轮验证: eager 路径并发稳定; graphed 并发 R3 续修）
4. **lightning loop 固定开销** —— 无 schedule 时 graph 化已解决; 带 schedule 生产
   路径仍是 eager+dispatch, 需 graph+lr-reschedule 混合方案

## 4. 达成度 vs 任务目标
- 2x-5x 训练提速目标: reflow_vae 达成 1.64x (56.6→34.6s/300step), 其余 1.2-1.5x;
  未达 2x+ 的差额主要在 (1)(2) 两个已定位瓶颈 —— R3 目标
- rift_dit 并发: 部分交付（竞态修复+稳定性验证, 线程安全捕获待 R3）
- 铁律遵守: 所有默认变更均有端到端实测+收敛门控背书, 无任何 torch.compile

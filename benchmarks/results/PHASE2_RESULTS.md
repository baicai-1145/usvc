# Phase-2 验收报告：GAN 系后端（sovits/rvc）训练与推理双路线极限压榨

日期: 2026-12-07 ｜ 分支: opt/mfu-v2 ｜ 数据集: .tmp/phase1/p8k10 (8000 clips / 11.04h) ｜ GPU: RTX 3080 Ti 12GB (sm86, FP16 TC 142.4 TFLOPS)

## 1. 核心指标总表

### 训练（300-step 端到端 wall, 同种子）
| 配置 | sovits b16/f64 | rvc b16/f512 |
|---|---|---|
| Phase-1 基线 (bf16 graph) | 49.8s | — |
| fp16 graph (Pure Torch) | 49.9s | — |
| fp16 + fused_disc (Triton) | **48.7s** | (见收敛门控) |

稳态 step 时间（大 batch, 与吞吐相关）：rvc bf16 394ms → fp16 382ms/step

### 推理（单流, 6.7s clip, RTF / x-realtime）
| 后端 | fp32 | fp16 (Phase-2 默认) | 参考上轮最佳 |
|---|---|---|---|
| sovits | 0.0076 (131x) | **0.0047 (213x)** | fp16 0.0044 (此前需手动 --half) |
| rvc | 0.0117 (85x) | **0.0067 (148x)** | fp16 0.00699 |

并发参考（上轮 serving dynamic batching）：sovits fp16 conc32 聚合 257x rt —— 单流 213x 同量级，无回归。

## 2. 关键修复（Phase-2 最大单项收益）

**fp16 推理从未走 CUDA graph**：`engine._run_model` 的 graphed 路径被
`self._autocast_dtype is None` 门控，fp16 推理因此全程 eager（CPU launch-bound），
比 fp32+graph 还慢（110x vs 131x）。移除门控后 fp16 达 213x —— 一行修复 +93% 推理吞吐。

## 3. dtype 裁决（fp16 vs bf16）

- 训练：fp16 稳态 kernel/步速持续快于 bf16（rvc 382 vs 394ms/step; sovits eager 378 vs 421ms）
- 收敛：300-step 同种子 loss 曲线 fp16 vs bf16 贴合（mel loss 终值 0.975 vs 1.000），零 NaN
- 推理：fp16 为默认 AMP（quality gate mel L2 1.24%/1.08% << 5%, f0 dev ~0% << 3%）
- **裁决：fp16 为训练+推理默认 AMP dtype**（configs 已更新, bf16-mixed 可回退）
- GradScaler: bf16-mixed 与 16-mixed 在 lightning 下 16-mixed 默认 scaler 开启;
  300-step 无发散即通过门控（长训稳定性属 Phase-3 观察项）

## 4. Triton 路线（fused_disc）

- task-21 fused discriminator chain 从 bf16-only 泛化到 fp16/bf16 双 dtype
- kernel 实测: fp16 253→242ms/step (-4.5%), bf16 283→245ms/step (-13.5%)
- 端到端 300-step: 48.7s vs 49.9s (fp16 eager-disc) —— 铁律验证「graph replay 下实测更快」
- notriton 自动回退 eager（dtype 路由不满足时 `_HAS_TRITON` 短路）——已验证 notriton 训练/推理全 PASS
- configs 默认开启 fused_disc: true

## 5. 精度敏感层 fp32 强制（新发现并修复）

1. **fp16 fcpe NaN 隐患**（Phase-1 遗留 bug）：fp16 conformer 线性注意力 softmax-kernel 溢出
   产生 NaN —— 验证 100% NaN 帧对应 fp32 清音帧，sanitize-to-0 语义精确；已修 preprocessing +
   infer 两条路径（否则 rvc pitch_token NaN→int64min→embedding 越界 crash，训练直接挂）
2. **STFT ComplexHalf**：fp16 autocast 下 mel-loss/在线 STFT 落入实验性 ComplexHalf 路径 ——
   `_spectrogram_torch` 与 `features/online.py` 均强制 fp32 计算（与离线提取器逐位一致）

## 6. MFU 分析（回答 Profile 问题）

- sovits 训练步: 5847 GFLOPs/step, kernel 242ms → 24.2 TFLOPS = **MFU 17%**（fp16 TC 峰值）
- 布局转换税: nchwToNhwc+nhwcToNchw 占 43ms/step (15.6% GPU 时间) —— channels_last 训练因
  激活显存 2-3x 在 12G 卡 OOM 确认不可行（b32/f128 实测）；Triton NHWC 融合 conv 是绕开路径
- conv fp16 在 nchw 下部分形状命中 analytic 慢核（ConvTranspose1d k16s8 c192: fp16 9.4ms vs fp32 1.9ms, benchmark=False 时）——训练因 cudnn.benchmark=True 规避；推理 graph 冻结期需注意
- rvc 长度分桶分析: 理论上限仅 1.16x（74% 短 clip 但长 clip 主导时长）且需变形状多 graph +
  改变 batch 组成（收敛可比性风险）——ROI 不足，**决策：不实施**，记录于案

## 7. 验收门控汇总

| 门控 | 结果 |
|---|---|
| sovits 300-step fp16+fused 收敛 vs bf16 基线 | PASS（曲线贴合, mel 0.979 vs 1.000, 零 NaN） |
| rvc 300-step fp16+fused | PASS（71.0s/300step, loss 正常收敛, 零 NaN） |
| verify_infer_e2e triton 路线 | 6/6 PASS |
| verify_infer_e2e notriton (Pure Torch) 路线 | 6/6 PASS |
| verify_infer_quality fp16 vs fp32 (mel L2/F0) | sovits 1.24%/0.16%, rvc 1.08%/0.00% —— ALL PASS（含 notriton 变体 0.72%/0.93%） |
| notriton 训练 60-step | PASS（31.4s, 全程纯 torch+cuda graph） |

## 8. 剩余瓶颈（Phase-3 候选）

1. **布局转换税 15.6%**：需要 NHWC-native fused conv 生成器链（Triton）——比 disc 融合大 3x 的收益面
2. conv MFU 17% 结构性上限：窄通道 conv1d 在 tensor core 上效率低；ConvTranspose 子像素重构
   （k16s8 → 2x conv1d k2 + pixelshuffle）可能 2-5x 提升该层
3. rvc b16/f512 padding 浪费 22%（分桶 1.16x ROI 不足未实施；若换长音频数据集需重估）
4. graph capture 一次性成本 ~20-25s（warmup+cudnn autotune）：多 shape 服务场景可预算捕获表
5. fp16 infonce/flow 数值：长训需观察（Phase-3 长训任务）

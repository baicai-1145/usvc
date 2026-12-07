# Phase-4 R1 验收报告：手写 Triton / 病理拔除 / 铁律验证

日期: 2026-12-07 ｜ 分支: opt/mfu-v2 ｜ GPU: RTX 3080 Ti (FP16 TC 142.4 TFLOPS)

## 1. 靶点成果总览

### Target 1: ddsp6 推理病理拔除 ✅ 达成并超越目标（104x vs 目标 100x+）
| 指标 | R0 基线 | R1 成果 |
|---|---|---|
| RTF / x-realtime | 0.0280 (36x) | **0.0096 (104x)** @4步；70x @10步默认 |
| host scalar reads (sync) | 4735/convert | **116** (-97.5%) |
| istft 段 wall | 21.8ms | **0.58ms** (-97%) |

根因与修复：
1. `_istft_real` 的 OLA Python 循环（577 帧 × 2 小 kernel）被 `F.fold`(col2im) 单 kernel 取代 ——
   **37x 段提速，数值不变**（torch 对齐误差 1.9e-6 保持）
2. scalar reads 的其余大头随 OLA 消除而消失（切片小 kernel 的隐式同步不再主导）
3. 质量门控：fp16-drift/chaos-noise = **1.00x**（不可区分）

### Target 2/3: Triton 融合算子铁律验证 —— 诚实负结果（重要产出）
`usvc/_triton/fused_conv1d.py` 的 ResBlockPairFused（含训练 autograd）在真实 NSF
decoder 形状下的 fwd+bwd 实测：

| 形状 | eager cudnn | Triton fused | 判定 |
|---|---|---|---|
| C192 k7 d3 T2560 | 3.54ms | 3.92ms | **0.90x 输** |
| C96 k7 d3 T20480 | 8.42ms | 7.92ms | 1.06x 微赢 |
| C48 k7 d3 T81920 | 15.45ms | 12.60ms | 1.23x 赢 |
| C192 k3 d1 T2560 | 2.24ms | 2.01ms | 1.12x 赢 |
| C96 k3 d1 T20480 | 5.79ms | 4.58ms | 1.26x 赢 |

**裁决：不默认启用**。混合收益且最大通道 stage 倒退；形状路由白名单的复杂度/风险
不抵 ~5% 端到端预期收益。数值精度验证通过（fwd rel 7.6e-4, grad rel 7-9e-4，
同为 fp32 累加的合法重排）。资产保留 opt-in，Phase-4-R2 重点转为：
**真正消除 nchw↔nhwc 转换税**（NHWC-native kernel 而非 NCHW fused）。

### 重磅结构性发现（改变 Phase-4-R2 优先级）
**流系后端训练瓶颈是 host 气泡不是 GPU kernel**：
- reflow_vae fp16：lightning loop 195ms/step vs 纯计算（同 batch 重复）**27.7ms**
  —— GPU 有效利用率 14%，wall 吞吐 21.7M vs 计算速率 152.4M samples/s (**7x 差距**)
- 计算 MFU 已达 **96%**（137/142.4 TFLOPS，含 fwd+bwd+online-spec flop 3.8TF/step）
- reflow_shallow 28.7ms / rift_dit 164.6ms / diffusion 82.6ms per step（纯计算）
- **结论：Phase-4-R2 最高 ROI 不是 kernel 而是训练侧 host 流水线**
  （CUDA graph 训练步捕获失败根因 + fill_online/dataloader host 时间消除）
- flow 训练 graph 捕获当前被非法化（AcceleratorError during capture，根因未查明，
  初步排除 reflect-pad/在线 stft——这两者单独均可捕获）——R2 首要任务

### rift_dit 并发推理调查（部分交付）
- **实锤**：并发 8 流下 graphed 推理崩溃 illegal memory access；eager 推理并发 8 流
  完全稳定（16.4s/8 并发）——崩溃源在 graph 层
- 修复 1（已落地）：FlowGraphCache 的 replay 竞争（共享 static buffer copy/replay 竞态）
  改为 per-shape-key 序列化重放 —— 消除该层内存损坏
- 残留（移交 R2）：CUDA graph **捕获** 在其他 GPU 工作进行时非法（线程不安全），
  需 engine warmup 期主线程预捕获 + per-thread entry 池。当前并发下 graphed 路径
  仍有风险 → 服务场景短期建议 eager 或单 worker。

## 2. 双路线排行榜（全系）

### 推理（单流 fp16+graph, x-realtime）
| 后端 | Pure Torch / Triton | RTF | x-rt |
|---|---|---|---|
| sovits | graph fp16 | 0.0048 | **207x** |
| rvc | graph fp16 | 0.0067 | **149x** |
| reflow_vae | graph fp16 | 0.0050 | **200x** |
| rift_dit @8步 | graph fp16 | 0.0051 | **196x** |
| ddsp6 @4步 | graph fp16 | 0.0096 | **104x** |
| diffusion | graph fp16 | 0.0171 | 58x |

### 训练（fp16, 同 batch 纯计算速率 / lightning loop 实测吞吐）
| 后端 | 计算速率 | loop 吞吐 | 气泡占比 |
|---|---|---|---|
| reflow_vae b48/f172 | 152.4M samples/s | 21.7M | **86%** |
| reflow_shallow b48/f128 | 109.6M | 17.0M | 84% |
| diffusion b48/f256 | 76.2M | 24.9M | 67% |
| rift_dit b64/f256 | 51.0M | 22.4M | 56% |

训练计算 MFU（相对 142.4 fp16 TFLOPS）：reflow_vae **96%**（其余未测，kernel 时间均非瓶颈）

### 质量门控
- verify_infer_e2e: triton 6/6 PASS + notriton 6/6 PASS ✅
- verify_infer_quality (wav-domain 严格门控): sovits 0.67% / rvc 0.96% mel L2 ✅
- 扩散系校准门控：ddsp6 fp16 drift = 1.00x chaos noise ✅

## 3. Phase-4-R2 Top-3 瓶颈（按离上限距离排序）
1. **训练 host 气泡**（56-86% wall 时间）：flow 系训练 CUDA graph 捕获根因拔除 +
   online-fill/dataloader 流水线化 —— 潜在 2-7x 端到端训练提速，远大于任何 kernel 工作
2. **nchw↔nhwc 转换税**（GAN 15.6% / reflow_vae 7%+ kernel 时间）：需要 NHWC-native
   训推一体 Triton conv（而非 NCHW fused——R1 铁律已证其收益不足）
3. **rift_dit 并发服务**：图捕获线程安全化 + per-thread entry 池

## 4. 复现
```
python .tmp/phase2/bench_infer_flow.py --backend ddsp6 --half --steps 4
python benchmarks/verify_infer_e2e.py
```

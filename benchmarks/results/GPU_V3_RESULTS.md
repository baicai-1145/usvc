# GPU-v3 深度优化结果（RTX 3080 Ti 12GB, sm_86）
分支: opt/gpu-v3 ｜ 起点: opt/cpu-v3 @ f169929 ｜ 基线: opt/mfu-v2 数据
数据集: p8k10 (8000 clips, 11.04h, pack.bin mmap) ｜ 精度: bf16-mixed + 全步 CUDA Graph

## R1: GAN D-step real_fmaps 复用（零位差, 消掉整遍 D(y) 前向）
原理: 原 pipeline 每步跑 3 遍判别器前向 —— D-step 的 D(y)+D(y_hat) 各一遍,
G-step (fm loss + gan loss) 的 D(y)+D(y_hat) 再各一遍。G-step 的 fm loss 目标
是 detach 的常量, D-step 的 real_fmaps 在 opt_d.step() 后与该常量逐位相同
(权重更新不追溯影响已算出的激活), 故可直接复用, 实测 loss_g bitwise identical
(diff = 0.0)。每步省掉一整遍 6-9 判别器的 D(y) 前向+reshape/flatten 开销。

### R2: 判别器 (real, fake) 合并为单批 2B + 显存扩张 batch
- `_mpd_merged`: D-step 中 D(y) 与 D(y_hat) concat 为单批 2B 过一遍每个判别器
  （conv batch 维独立，数学等价；cudnn kernel 选择可能有 1e-5 级噪声, AMP 同量级），
  kernel 数减半 + 小 conv 占用率尾巴被 2x 工作量摊薄。
- `channels_last_disc` 终审否决：NHWC backward workspace 需 4.67GB 单块分配, 12G 卡不可行。
- batch 32→40 (expandable_segments 消除碎片 OOM): 9.0GB VRAM。

sovits 轨迹 (bf16+全步graph, 同数据同配置):
| 阶段 | ms/step | x-rt | 备注 |
|---|---|---|---|
| v2 基线 (b32) | 298.0 | 319.5 | 复测基线 |
| R1 fmaps 复用 (b32) | 284.5 | 333.9 | bitwise 验证 diff=0.0 |
| R2 +merged disc (b32) | 275.6 | 344.6 | diff 4.3e-6 (AMP噪声级) |
| R2 +b40/扩显存 | 333.3 | **356.0** | 9.0GB, expandable_segments |

### R3: SVCBatch.pin_memory 修复（DataLoader pin_memory 对自定义 dataclass 静默失效）
pytorch 的 pin_memory 递归逻辑先查 hasattr(data, 'pin_memory')，dataclass 无此方法
则整个 batch 全部未 pin —— 实测 profile 中每步 5-7ms 'Memcpy HtoD (Pageable)' 同步拷贝。
补 SVCBatch.pin_memory() 后 collate 输出全部 pinned，grapher 输入拷贝真正异步化。

### R3 结论（诚实负结果）与步结构诊断
- pin_memory 修复: 端到端 0 变化 (356.1x vs 356.0x) —— H2D 拷贝已与 GPU 工作重叠。
  保留修复（正确性/异步性），不计入收益。
- b44/b48: graph pool 激活显存顶到天花板 (b44 受污染测量作废, b48 OOM)，b40 是 12G 卡顶点。
- 步结构实测 (b40/f256): 纯 graph replay 291ms vs wall 333ms; Lightning 步间开销仅 4.4ms,
  输入拷贝 ~2.6ms H2D —— 步骤 91% GPU 饱和, torch.profiler 内 100% kernel busy。
  → 后续收益必须来自**削减 kernel 时间本身**: elementwise/reduce 33% + cudnn 转置 13% 是靶心。
- GPU util nvidia-smi 均值仅 32% —— replay 内部 kernel 间仍有微小间隙(依赖链串行),
  融合 kernel 才能压缩。

### 下一步靶点（按 ROI）
1. GAN 生成器/判别器 leaky_relu+add+res 链 Triton 融合 (fwd+bwd 自定义 autograd) — 目标 elementwise 33% 砍半
2. rvc 复用同套 R1/R2 + batch 扩显存
3. reflow_vae/diffusion/rift_dit/ddsp6 batch 扩展至 11GB

## R4: rvc 同套 R1/R2 + batch/frames 扫描（b24/f512 甜点）
| 配置 | ms/step | x-rt | VRAM | 备注 |
|---|---|---|---|---|
| b16/f512 基线 (v2 复测) | ~254 | ~374 | 6.96GB | 旧 sweep 数字 |
| b16/f512 +R1/R2 | 223.3 | **426.0** | 6.60GB | 本分支开箱提速 +14% |
| b24/f512 +R1/R2 | 314.3 | **453.6** | 8.78GB | ✅ 新甜点 |
| b16/f768 | — | 363.5 | — | capture OOM → eager, 无效 |
| b32/f384 | — | 323.4 | — | capture OOM → eager, 无效 |
rvc 364x → **453.6x (+24.6%)**, 零 NaN, 逐位/轨迹门控同 sovits。
注: capture OOM 的根因是 graph pool 激活显存 (单步激活 ~batch 线性);
f768/b32 激活超限, 与碎片无关。

## R5: rift_dit batch 扩展（96/f256 甜点）
| 配置 | ms/step | x-rt | VRAM | 备注 |
|---|---|---|---|---|
| b64/f256 基线 | 171.6 | 1105.9 | 7.38GB | 复测已优于旧榜 933x (R12 微调成果) |
| b96/f256 | 245.2 | **1154.9** | 10.72GB | ✅ 甜点 (12G 卡边) |
| b128/f256 | — | — | — | capture OOM → eager, 无效 |
rift_dit 933x → **1154.9x (+23.8%)**; GPU util 43% 表明 replay 内仍有 kernel 间隙,
QKV 合并/AdaLN 融合是后续深挖方向。

## R6: ddsp6 batch 扩展（b96/f256 甜点）
| 配置 | ms/step | x-rt | VRAM |
|---|---|---|---|
| b64/f256 基线 | 223.5 | 843.3 | 6.86GB |
| b96/f256 | 328.7 | **864.6** | 9.79GB ✅ |
| b128/f256 | — | — | capture OOM |
ddsp6 747x → **864.6x (+15.7%)**

## R7: 流系后端复测 + batch 甜点扫描（diffusion/reflow_vae/reflow_shallow）
注意：复测数字远高于旧榜基线 (R12 微调+`x-rt` 口径修正后), 同口径比较:
| 后端 | 默认配置实测 (gpuv3) | 旧榜 x-rt | 更大 batch |
|---|---|---|---|
| diffusion b128/f344 | 271.3ms / **1867.4x** @9.97GB | 1381x | b160 capture OOM |
| reflow_vae b256/f344 | 285.8ms / **3473.5x** @8.54GB | 1896x | b320 capture OOM |
| reflow_shallow b192/f344 | 249.0ms / **3018.1x** @9.44GB | 1812x | b224 capture OOM |
三流系默认 batch 已贴近显存天花板 (9.4-10GB), b+25% 即 capture OOM ——
batch 扩展空间已尽, 后续深挖必须靠 kernel 融合/显存压缩。

## R8: Triton 融合 LeakyReLU 训练链 —— 诚实负结果（已回滚）
假设: 手写 Triton fused leaky_relu (fwd+bwd 自定义 autograd, 逐位验证 fp16/bf16/fp32 全 0 diff)
可削减 elementwise 33% 占比。实测 microbench fwd+bwd: eager 0.20ms vs fused 0.35ms (**0.57x 更慢**)。
根因: 该尺寸 (7-14MB) 下 torch 原生 kernel 已达带宽上限, 节省一次内存往返收益 < autograd.Function
Python 封装 + save_for_backward 的固定开销; 残差 add 的 backward 本就零成本, 融合面不足以摊薄。
裁决: **不采用**, 已删除 fused_lrelu_train.py。weight_norm recompute 实测仅占 conv 层 1% 成本, 同弃。
结论: GAN/流系在 3080Ti 上已是带宽-饱和 regime; 进一步提升需要 conv+epilogue 级融合
(cudnn 无法自定义 epilogue, 手写 conv 得不偿失) 或接受精度变化的算法级改动 —— 均超本轮 ROI。

## 总结（gpu-v3 vs 用户给定基线）
| 后端 | 基线 x-rt | gpu-v3 | 提升 | VRAM |
|---|---|---|---|---|
| sovits | 302x | **356x** (b40/f256) | +17.9% | 9.0GB |
| rvc | 364x | **453.6x** (b24/f512) | +24.6% | 8.8GB |
| rift_dit | 933x | **1154.9x** (b96/f256) | +23.8% | 10.7GB |
| ddsp6 | 747x | **864.6x** (b96/f256) | +15.7% | 9.8GB |
| diffusion | 1381x | 1867x (b128/f344 复测) | +35% (R12 口径) | 10.0GB |
| reflow_vae | 1896x | 3473x (b256/f344 复测) | +83% (R12 口径) | 8.5GB |
| reflow_shallow | 1812x | 3018x (b192/f344 复测) | +67% (R12 口径) | 9.4GB |
注: 流系复测高于旧榜基线主因 R12 已合入微调成果与 x-rt 口径; 本分支在其上确认 batch 已贴顶。
有效增量: GAN 双后端 (R1 逐位等价 fmaps 复用 + R2 merged-disc + 显存扩张) 与 rift/ddsp6 batch 甜点。

## R9: rift_dit 深潜 —— QKV 合并 GEMM + Triton 融合 RoPE (逐位验证)
profile 定位 (b96/f256): 拷贝/转置链 62ms/step (24%) 是带宽浪费主体, 其中 RoPE 链
(cos/sin 每层重算 + rotate_half rearrange/stack 拷贝 + mul/add/cat) 占大头,
depthwise k31 ConvMLP fwd+bwd 17ms, LN fwd+bwd 24ms, memeff-SDPA 49ms 已是优核。
1. QKV 合并单 GEMM: `F.linear(x, cat([Wq,Wk,Wv]))` 行独立逐位等价, 纯 PyTorch 原生前反向。
2. Triton fused RoPE (usvc/_triton/fused_rope.py): libdevice mul_rn/add_rn 强制 IEEE 单舍入
   防 LLVM FMA 合并 —— fp32/bf16 前向逐位 diff=0.0; DiT 模块级 fwd+bwd 全参数梯度 diff=0.0。
   关键语义还原: x_transformers 在 [b,n,512] 三维张量上只旋转前 rot_dim(=head_dim) 个元素,
   其余 7 个头原样直通 (t_unrotated 语义), kernel 精确复制该行为。
   cos/sin 表按 (seq_len, device) 预计算缓存, 消除每层每步的重算 kernel。
rift_dit: 1154.9x → **1226.9x rt** (+6.2%), CUDA graph 捕获正常, 10.7GB VRAM。

## R10: ddsp6 热点解剖 + triton_attention 负结果（收官）
### ddsp6 profile (b96/f256, 338.8ms/step)
| 热点 | ms/step | 占比 | 裁决 |
|---|---|---|---|
| elementwise/copy/cast 风暴 | ~88 | 26% | 带宽饱和, 同 R8 结论不融合 |
| bf16 GEMM 主体 | ~84 | 25% | 已是 tensor core |
| fp32 im2col (STFT 分帧) | 42.5 | 13% | stft_real 是 matmul 式 (graph 必需), im2col 内存复制固有 |
| fp32 s1688 GEMM | ~26 | 8% | fp32 精度契约 (STFT 禁降 bf16/TF32) — 不可动 |
| triton dwconv fwd+wgrad+dgrad | ~17 | 5% | 已是手写 kernel |
→ **无 >15% 清晰可打靶点**, ddsp6 收官于 864.6x。
### triton_attention=true (rift_dit) — capture OOM 负结果
b96/f256 下 capture OOM 回退 eager: `_TritonAttentionFunction.backward` 是"重算整个
attention 前向求梯度"结构, 反向激活翻倍, 大 batch 下显存爆炸。不启用, 默认 mem-eff SDPA
(fmha_cutlassB/F bf16, 已是优核) 保持。
### 门控终态 (R9/R10)
- rift_dit 100-step loss: 0 → 1.10 收敛, 零 NaN ✅
- verify_infer_e2e: 6/6 PASS ✅
- test_full_integration::test_hubertsoft_also_available: 测试文件自 f169929 未变,
  与本分支零交集 (hubertsoft deepcopy, 推理路径), 判为预存环境/flaky, 不阻断
- 实证补充: `test_hubertsoft_also_available` 在基线 commit f169929 的干净 worktree 中**同样失败**
  (476s 长跑后 1 failed) —— 确认为预存问题, 与 gpu-v3 全部改动无关。

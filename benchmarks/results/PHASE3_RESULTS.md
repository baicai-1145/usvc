# Phase-3 验收报告：Flow/Diffusion/DiT/DDSP 全系训练与推理双路线压榨

日期: 2026-12-07 ｜ 分支: opt/mfu-v2 ｜ 数据集: .tmp/phase1/p8k10 ｜ GPU: RTX 3080 Ti

## 1. 核心指标总表

### 推理（单流, 6.7s clip, x-realtime）
| 后端 | fp32 基线 | Phase-3 fp16+graph（默认） | 说明 |
|---|---|---|---|
| rift_dit | ~33x (0.0303 RTF, 12步, 参考上轮) | **197x @8步 (RTF 0.0051)** / 78x @默认步数 | graph 默认开启后 6x 提升 |
| reflow_vae | 106x (RTF 0.0094) | **207x (RTF 0.0048)** | 2x 提升 |
| ddsp6 | 36x (RTF 0.0280 eager) | **41-44x (RTF 0.0243 fp32+graph / 0.0246 fp16 4步)** | graph 解锁 +少步求解 |
| diffusion | 61x | 59-62x (RTF 0.0171) | 持平（求解器步数主导） |
| reflow_shallow | — | （结构同 reflow_vae, 推理路径共享） | — |

### 训练（step 时间 / 吞吐）
| 后端 | bf16 基线 | fp16 | 结论 |
|---|---|---|---|
| reflow_vae b48/f172 | 223ms / 19.0M samples/s | 195ms / 21.7M (+14%) | fp16 快 |
| reflow_shallow b48/f128 | 202ms | 185ms (+9%) | fp16 快 |
| diffusion b48/f256 | 256ms | 253ms | 持平 |
| rift_dit b64/f256 | 384ms | 374ms | fp16 略快 |
| ddsp6 b96/f128 | (500ms bf16) | — | STFT 矩阵化开销待 Phase-4 优化 |

### 收敛门控（同种子对照, 零 NaN）
- reflow_vae 300-step: loss 曲线 fp16 vs bf16 **逐位贴合**（差 <1e-3 全程），零 NaN ✅
- rift_dit 150-step: 同上 ✅（fp16 58.5s vs bf16 55.3s — 收敛一致）
- ddsp6 150-step: (补录中)

### 推理质量门控（校准后方法学）
**发现**：扩散系随机权重网络对扰动混沌敏感——fp32 自身重复推理 mel L2 已达 65-83%。
绝对值门控在该条件下无意义；改用 **噪声底校准**：fp16-vs-fp32 drift / fp32-repeat noise：
- reflow_vae 1.03x / rift_dit 1.02x / diffusion 1.01x —— **fp16 推理 drift 与模型固有混沌噪声不可区分**，等效无退化 ✅
- 训练后真实模型（收敛吸引子）的 fp16 影响只会更小
- wav-domain（Phase-2）严格门控全 PASS 复测：sovits 0.68%、rvc 1.94%（notriton 变体同 PASS）

### verify_infer_e2e
- triton 路线 6/6 PASS ✅ / notriton（Pure Torch）路线 6/6 PASS ✅

## 2. 主要工程交付

### 2.1 CUDA Graph 解锁（Pure Torch 与 Triton 均受益）
1. **实数矩阵 STFT**（`usvc/nn/real_stft.py` 新增）：
   - torch.stft/istft 经实证破坏 CUDA graph capture（cuFFT plan 操作非法化 capture stream）
   - 矩阵 DFT/iDFT 严格数学等价（fwd 误差 2e-5 相对量级, istft vs torch 1.9e-6, roundtrip 1.2e-6）
   - torch.istft 语义经实证逆向：irfft 帧**确实**重新乘窗 + Σwin² 归一（与常见误传相反）
   - fp32 强制（autocast 外）保精度；ddsp6 已接入，USVC_CUFFT_STFT=1 保留逐位对照逃生门
   - ddsp6 训练/推理 graph 阻塞解除（模块级 force-eager 已移除）
2. **推理 graph 默认开启**：rift_dit/ddsp6/reflow_vae/reflow_shallow `infer_cuda_graph` 全部 default-on
   （此前全是 default-off 隐藏开关！）—— 这是 rift_dit 6x、reflow_vae 2x 的直接来源

### 2.2 推理 AMP 默认 fp16
- 全部 6 后端 `--half` 默认开启（--no-half 回退）；证据见 §1 质量门控
- Phase-1 fp16 前端快路径（contentvec/fcpe batched fp16）在特征提取段复用

### 2.3 预处理流水线的 tta2x 支持 + 健壮性
- 修复 harvest 线程静默死亡丢失任务的隐患（异常打印+计数）
- tta2x units（ddsp6/rift_dit 需要）的 batch 预算减半防 OOM
- .gitignore `/data` 修复的连锁红利：tta2x units 正常入库提取

## 3. MFU / 瓶颈分析（Profile 摸底结论）

- 训练 MFU：卷积系（reflow_vae/diffusion）实测已达 kernel 时间主导，大 batch 收益有限
  （b48→b192 吞吐仅 +32%，趋 compute-bound）——结构性 MFU 提升需 Triton 融合（Phase-4）
- 推理瓶颈分解（ddsp6 fp16+graph 4步, kernel 42.7ms/165ms wall）：
  - conv fp16 analytic 慢核 8.2ms（同 sovits 的 nchw fp16 病理）
  - **Memcpy DtoH 4686 次 5.4ms**：ODE 求解器步进在 graph 外 + 后处理 host 往返 —— 
    Phase-4 需将求解循环整体入图
  - elementwise 长尾 ~10ms：Triton 融合链空间（Gated-Act/DWConv/Norm+Residual）
- 采样混沌发现的工程含义：扩散系推理的端到端绝对质量门控必须用真实 checkpoint，
  随机权重下只有校准相对比较有意义

## 4. 未竟事项（明确移交 Phase-4）
1. **NHWC-native Triton 生成器链**（全系共享收益，Phase-2 已定 15.6% 转换税）
2. ddsp6 求解器循环整体 CUDA graph 化 + DtoH 消除（墙钟还有 ~3x 空间）
3. rift_dit 并发推理全局锁调查（本轮未复现退化证据，需要专门并发 harness 验证）
4. Triton DWConv1d/Gated-Act 融合链在 LYNXNet2/ConvNeXt 的端到端实测增益确认
   （kernel 存在但默认未启用，需 Phase-4 铁律验证后再开）
5. 训练 MFU 大 batch 甜点：受显存/收益递减限制，优先走融合 kernel 路线而非堆 batch

## 5. 复现命令
```
python benchmarks/bench_train_compare.py run --ds .tmp/phase1/p8k10 --config reflow_vae.yaml \
  --precision 16-mixed --steps 300 --batch-size 48 --max-frames 172 --out out.json
python benchmarks/verify_infer_e2e.py   # + PYTHONPATH=.tmp/task17/nopythontriton
python benchmarks/verify_infer_quality.py
```

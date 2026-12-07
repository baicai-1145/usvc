# usvc

统一 SVC（歌声转换）框架：共享预处理、可插拔后端、统一的训练与推理流程。从七个参考项目中提炼精华，零历史包袱的干净代码库。

**[English](README.md)** | **中文**

一个框架，七个后端：

| 后端 | 来源项目 | 类型 |
|------|---------|------|
| `ddsp6` | DDSP-SVC 6.x | DDSP + Rectified Flow |
| `diffusion` | Diffusion-SVC | DDPM（WaveNet 去噪器）|
| `rift_dit` | RIFT-SVC | Flow Matching（DiT）|
| `sovits` | so-vits-svc 4.1 | GAN（NSF HiFi-GAN）|
| `rvc` | RVC | GAN（NSF HiFi-GAN）|
| `reflow_vae` | DDSP-SVC reflow | Rectified Flow（独立）|
| `reflow_shallow` | — | 浅扩散增强器 |

`rvc` 和 `sovits` 支持通过 `reflow_shallow` 或 `diffusion` 增强器进行浅扩散增强。

## 安装

### Linux（NVIDIA CUDA）

```bash
# 1. 先装 CUDA 版 PyTorch
pip install torch --index-url https://download.pytorch.org/whl/cu128
# 2. 安装 usvc
pip install usvc
```

全步手写 CUDA Graph、`bf16`/`fp16` AMP、`channels_last`、单文件 `mmap` 数据集与可选手写 Triton 算子开箱即用——**零 `torch.compile` 依赖**（无编译等待，Windows 纯 PyTorch 同速）。运行 `usvc-checkenv` 验证。

### Windows（NVIDIA CUDA）

```bash
# 1. 先装 CUDA 版 PyTorch
pip install torch --index-url https://download.pytorch.org/whl/cu128
# 2. 安装 usvc（含可选 GUI）
pip install usvc[gui]
```

所有核心 GPU 加速（手写 CUDA Graph、`bf16`/`fp16` AMP、`channels_last`、实矩阵 STFT/iSTFT、packed 流式读取）均为**纯 PyTorch 实现，零 `torch.compile` 且不依赖 Triton**，Windows 开箱即享同等全速。

### Apple Silicon（macOS MLX）

```bash
pip install usvc mlx
```

原生支持 Apple Silicon（M1–M4）MLX 预处理、训练与推理：默认 `fp16`/`bf16` AMP、`mx.compile` 与面向机械盘/统一内存优化的单文件容器流式加载器（`MlxPackDataLoader`）。

### 纯 CPU（无需 GPU）

```bash
pip install usvc
```

全部 6 个推理后端（**6/6 PASS**，x86 AVX-512 CPU 可达实时）、全部 7 个训练后端（**7/7 零 NaN**）与多进程 CPU 预处理开箱即用，内置最优线程调度、静态 `weight_norm` 折叠与 `channels_last` 加速。

### 验证环境

```bash
usvc-checkenv
```

需要 Python ≥ 3.10。支持 NVIDIA GPU（推荐 Ampere+ 以启用 `bf16` 与 `channels_last`）、Apple Silicon（MLX）及纯 x86/ARM CPU。

### 预训练权重

基础模型（ContentVec、声码器、F0 提取器）在首次使用时**自动下载**，
无需手动配置。如需预下载或使用自定义路径，设置环境变量
``USVC_PRETRAINED_DIR``。

各 SVC 后端底模（用于微调）可从
[ModelScope](https://www.modelscope.cn/models/baicai1145/usvc-pretrained)
或 [HuggingFace](https://huggingface.co/baicai1145/usvc-pretrained) 下载：

| 目录 | 内容 |
|------|------|
| `pretrained/contentvec/` | ContentVec 编码器（HF 格式）|
| `pretrained/nsf_hifigan/` | PC-NSF-HiFiGAN 声码器 |
| `pretrained/hubert/` | HubertSoft（so-vits-svc 4.0）|
| `pretrained/rmvpe/` | RMVPE 基频提取器 |
| `pretrained/fcpe/` | FCPE 基频提取器 |
| `pretrained/base_models/` | 各后端底模（ddsp6/sovits/rvc/rift_dit/...）|

```bash
# 下载全部（可选——基础模型首次使用时自动下载）
# HuggingFace:
hf download baicai1145/usvc-pretrained --local-dir pretrained
# ModelScope:
modelscope download --model baicai1145/usvc-pretrained --local_dir pretrained
```

## 快速开始

### 推理

```bash
# 转换音频文件（任意后端）
usvc-infer input.wav \
    --config configs/sovits.yaml \
    --ckpt experiments/sovits/last.ckpt \
    --output output.wav \
    --trans 0

# 开启浅扩散增强
usvc-infer input.wav \
    --config configs/sovits.yaml \
    --ckpt experiments/sovits/last.ckpt \
    --shd \
    --reflow-config configs/reflow_shallow.yaml \
    --reflow-ckpt experiments/reflow_shallow/last.ckpt
```

### 训练

```bash
# 1. 整理音频 + 初始化元数据
usvc-preprocess init data/myds --src /path/to/raw --sr 44100 --hop 512

# 2. 提取特征（config-hash 去重：重复运行会跳过已完成的特征）
usvc-preprocess run data/myds --backend sovits --device cuda

# 3. 训练
usvc-train --config configs/sovits.yaml \
    --data-dir data/myds \
    --exp-dir experiments/sovits
```

## 性能基准

以下数据均基于真实 M4Singer 音频实测，全部通过严格质量门控（零 NaN、推理 mel L2 ≤ 5%、F0 偏差 ≤ 3%、零 `torch.compile`）。

### 1. NVIDIA RTX 3080 Ti（纯 PyTorch / 零 `torch.compile`）

- **预处理（8,000 条 / 11.04 小时 M4Singer，`fcpe`）**：`364.3s → 49.9s`（**798× 实时**，**7.3× 加速**，GPU 利用率 92.6%）；特征磁盘 `2.17 → 0.102 GB/h`（**21.3× 压缩**），总容器 `0.248 GB/h`（**12× 压缩**）。
- **训练（7/7 全步 CUDA Graph + `bf16` + `CL-train` + `mmap` pack，零 NaN）** 与 **推理（6/6 默认 `fp16` + CUDA Graph）**：

| 后端 | 训练速度 | 训练显存 | 推理速度 | 推理 RTF |
|------|----------|----------|----------|----------|
| `reflow_vae` | **1,896× 实时** | 8.34 GB | **~200× 实时** | 0.0050 |
| `reflow_shallow` | **1,812× 实时** | 9.24 GB | —（增强器） | — |
| `diffusion` | **1,381× 实时** | 9.79 GB | **146× 实时** | 0.0068 |
| `rift_dit` | **933× 实时** | 7.21 GB | **196× 实时** | 0.0051 |
| `ddsp6` | **747× 实时** | 6.71 GB | **104× 实时**（4 步） | 0.0096 |
| `rvc` | **364× 实时** | 6.68 GB | **149× 实时** | 0.0067 |
| `sovits` | **302× 实时** | 7.73 GB | **207× 实时** | 0.0048 |

### 2. 纯 CPU（Xeon Gold 6248，6c/12t AVX-512，`CUDA_VISIBLE_DEVICES=""`）

- **预处理（400 条，`fcpe`）**：`690.3s → 289.5s`（**7.0× 实时**，**2.38× 加速**），采用进程级并行、分桶 `contentvec` 批处理与 3× `fcpe` 去重。
- **推理（6/6 PASS，3.7×–13.1× 加速）** 与 **训练（7/7 零 NaN，1.34×–2.17× 加速）**：

| 后端 | CPU 训练 | 训练加速 | CPU 推理 | 推理加速 |
|------|----------|----------|----------|----------|
| `reflow_shallow` | **11.19× 实时** | 1.81× | — | — |
| `reflow_vae` | **9.49× 实时** | 1.84× | **1.83× 实时**（RTF 0.545） | 5.6× |
| `diffusion` | **5.01× 实时** | 2.10× | **1.46× 实时**（RTF 0.685） | 7.5× |
| `rift_dit` | **4.45× 实时** | 2.17× | **0.72× 实时**（RTF 1.383） | 13.1× |
| `ddsp6` | **3.96× 实时** | 1.91× | **1.31× 实时**（RTF 0.761） | 8.0× |
| `sovits` | **0.55× 实时** | 1.49× | **1.73× 实时**（RTF 0.579） | 4.7× |
| `rvc` | **0.39× 实时** | 1.34× | **1.14× 实时**（RTF 0.877） | 3.7× |

### 3. Apple Silicon M4（MLX + 外接 2T 机械硬盘）

- **预处理（1,500 条 / 2.06 小时，2T HDD）**：`490.9s → 312.9s`（`main` 基线 **23.7× 实时**，单 `pack.bin`，特征体积 **12.3× 压缩** 至 `0.181 GB/h`）。
- **推理（`fp16` + `mx.compile`，零 NaN，mel L2 ≤ 0.17%）**：`reflow_vae` **92.0×**、`frontend` **78.2×**、`ddsp6` **45.3×**、`rift_dit` **30.7×**、`vocoder` **24.9×**、`sovits` **22.4×**、`diffusion` **12.9×**、`rvc` **12.6×**。
- **训练（`bf16` + `mx.compile` + `async_eval` + `MlxPackDataLoader`）**：`reflow_vae` 纯 GPU **141.0×** / 2T HDD 流式 **136.4×**（98.8% GPU 利用率）、`reflow_shallow` **131.1×**、`rift_dit` **86.7×**。

## 后端对比

| 后端 | 域 | 采样率 | Hop | 内容编码器 | 默认 F0 | 浅扩散 |
|------|-----|--------|-----|-----------|---------|--------|
| `ddsp6` | mel | 44.1k | 512 | ContentVec（TTA 2x）| FCPE | — |
| `diffusion` | mel | 44.1k | 512 | ContentVec | FCPE | — |
| `rift_dit` | mel | 44.1k | 512 | ContentVec（TTA 2x）| FCPE | — |
| `reflow_vae` | mel | 44.1k | 512 | ContentVec | FCPE | — |
| `sovits` | wav | 44.1k | 512 | ContentVec | FCPE | ✅ reflow / diffusion |
| `rvc` | wav | 48k | 480 | ContentVec | FCPE | ✅ reflow / diffusion |
| `reflow_shallow` | mel | 44.1k | 512 | —（以 sovits/rvc mel 为条件）| — | 本身是增强器 |

**mel 域**后端先采样 mel 频谱，再通过共享的 NSF HiFi-GAN 声码器重建音频。**wav 域**后端（sovits/rvc）直接用内置的 GAN 生成器生成音频。

## CLI 参考

```text
usvc-preprocess init   # 整理音频 + 初始化 meta.json
usvc-preprocess run    # 提取特征（units/f0/mel/rms）

usvc-train             # 训练任意后端

usvc-infer             # 离线推理（所有后端）
  --config        -c   后端配置 YAML
  --ckpt               模型权重
  --vocoder-dir        声码器目录（mel 域后端）
  --output        -o   输出路径
  --trans              变调（半音）
  --spk                说话人 ID
  --steps              采样步数（rift_dit / reflow / diffusion）
  --f0-method          rmvpe | fcpe（运行时覆盖）
  --noice-scale        GAN 噪声尺度（rvc/sovits）
  --formant-shift      共振峰偏移（半音）
  --vocal-register-shift   音区偏移（mel 域，半音）
  --resample-sr        输出重采样率
  --target-loudness    转换前 LUFS 响度归一化
  --rms-mix-rate       输出 RMS 包络匹配（0–1）
  --protect            RVC 源特征保护（0–0.5）
  --index-path         特征检索索引
  --cluster-path       聚类模型
  --shd                开启浅扩散（rvc/sovits）
  --reflow-config      Reflow 增强器配置
  --reflow-ckpt        Reflow 增强器权重
  --diffusion-config   Diffusion 增强器配置
  --diffusion-ckpt     Diffusion 增强器权重
  --k-step             浅扩散步数（20–1000）
  --t-start            Reflow ODE 起始时间（0–1）
  --ds-cfg             Rift-DiT DS 分类器自由引导
  --spk-cfg            Rift-DiT 说话人 CFG
  --skip-cfg           Rift-DiT skip CFG
```

## 致谢

本框架基于以下项目的工作构建：

- [DDSP-SVC](https://github.com/yxlllc/DDSP-SVC) — DDSP6、reflow、LYNXNet
- [Diffusion-SVC](https://github.com/CNChTu/Diffusion-SVC) — DDPM、WaveNet 去噪器
- [RIFT-SVC](https://github.com/Pur1zumu/RIFT-SVC) — Flow matching、DiT
- [so-vits-svc](https://github.com/svc-develop-team/so-vits-svc) — GAN、NSF HiFi-GAN
- [RVC](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI) — GAN、ContentVec、检索
- [ContentVec](https://github.com/auspicious3000/contentvec) — 语音表征
- [NSF-HiFiGAN](https://github.com/openvpi/SingingVocoders) — 神经源滤波器声码器
- [RMVPE](https://github.com/yxliang20/RMVPE) / [FCPE](https://github.com/CNChTu/FCPE) — 基频提取

## 许可证

MIT

# MLX Phase 1 (opt/mlx-v2) — throughput ledger

硬件：MacBook Air M4 (4P+6E, 8-core GPU), 16 GB unified memory; 数据集在 2T HDD (冷读~25-40 MB/s 顺序, 小文件~2 s/clip 冷读)。
Corpus: M4Singer/flac 23350 clips @44.1kHz PCM16 (total 4.6 GB flac, 32.26 h).

所有 x-realtime 均含 CPU flac decode + 44k/16k resample + GPU forward + zstd codec + 容器写入的全链路开销。

## fp32 optimized (mlx_n1500_fp32, units+f0 仅)
- wall_s 342.2 s for 1500 clips (2.062 audio-h) -> x-realtime 21.7x
- s/audio-h 165.9 s
- stage 119.8 s (音频一次入容器 flac/pcm16) -> stage x-rt 62.0x
- features bytes 400.1 MB / 2.062 h = 0.181 GB/audio-h
- stage bytes 431.7 MB (pcm16 flac 音频容器,一次性) = 0.195 GB/audio-h
- files_written: 3 (pack.bin / pack.idx / pack.meta)

内容成本对比(全量 32.26 h 外推):
- features-only: 32.26 * 0.181 = 5.83 GB  (units+f0)
- 写入文件数: 3 vs 传统 torch .pt 5*23350=116,750 + 46,650 staged wav = ~163k 文件

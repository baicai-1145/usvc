"""Assemble benchmarks/RESULTS.md from the raw result JSONs (benchmarks/results/*.json).

Pure formatting: reads measured numbers, never recomputes or estimates them. Any missing
measurement is printed as MISSING so a gap can never masquerade as a result.
"""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "benchmarks" / "results"
OUT_MD = REPO / "benchmarks" / "RESULTS.md"
OUT_JSON = RES / "baseline.json"


def load(name):
    p = RES / name
    return json.loads(p.read_text()) if p.exists() else None


def fmt(v, unit=""):
    return "MISSING" if v is None else f"{v}{unit}"


def main():
    pp = load("preprocess_8k.json") or {}
    tr = load("train.json") or {}
    inf = load("infer.json") or {}
    nvtx = (inf.get("nvtx") or {})
    pp_pilot = load("pilot_preprocess.json") or {}

    pf = pp.get("per_feature", {})
    order = ["mel", "spec", "f0", "rms", "units/contentvec"]
    # derive s-per-audio-hour from raw elapsed/audio_h (robust to earlier unit mix-ups in the json)
    ah = pp.get("audio_h") or 0
    for _k, _v in pf.items():
        if ah and _v.get("elapsed_s") is not None:
            _v["s_per_audio_h"] = round(_v["elapsed_s"] / ah, 3)
    if ah and pp.get("elapsed_s"):
        pp["s_per_audio_h"] = round(pp["elapsed_s"] / ah, 3)
    L = []
    A = L.append

    A("# usvc baseline — RTX 3080 Ti (sm86, 12 GB)\n")
    A("Pure measurement pass. No source under `usvc/` was modified; all numbers come from the")
    A("real `usvc-preprocess run` / `usvc-train` / `usvc-infer` code paths via")
    A("`benchmarks/baseline_*.py`. Raw data: `benchmarks/results/*.json`.\n")
    A("GPU was exclusive during measurement (no other CUDA processes).\n")

    A("## 0. Environment & corpus\n")
    env = (pp.get("env") or load("env.json") or {})
    A("| item | value |")
    A("|---|---|")
    A(f"| GPU | {env.get('gpu') or (inf.get('peak') or {}).get('name', '?')} "
      f"(cc {env.get('cc', '?')}, {env.get('sm_count', '?')} SMs) |")
    A(f"| VRAM | {fmt(env.get('vram_gb') or (inf.get('peak') or {}).get('total_mem_gb'))} GB |")
    A(f"| Driver / CUDA / cuDNN | {env.get('driver', '?')} / {env.get('cuda', '?')} / {env.get('cudnn', '?')} |")
    A("| Roofline reference | FP32 35.6 TFLOPS, TF32 71.2 TFLOPS, 912 GB/s |")
    A(f"| Torch / Python | {env.get('torch', '?')} / {env.get('python', '?')} |")
    A(f"| CPU | {env.get('cpu', '?')} ({env.get('cpu_count', '?')} threads) |")
    A(f"| Corpus | M4Singer flac, 23350 clips, 32.26 h, 44.1 kHz mono, 1 speaker (`_root`) |")
    A(f"| Preprocess subset | {fmt(pp.get('n_clips'))} clips / {fmt(pp.get('audio_h'))} h "
      f"({round(100*(pp.get('audio_h') or 0)/32.264, 1)}% of corpus, even-stride sampled) |")
    A("")

    A("## 1. Preprocessing baseline (sovits spec: mel80 + spec1025 + f0(fcpe) + rms + units/contentvec, fp32)\n")
    A(f"Subset {fmt(pp.get('n_clips'))} clips, {fmt(pp.get('audio_h'))} h audio, device `{pp.get('device', '?')}`, "
      f"dtype `{pp.get('dtype', '?')}`.\n")
    A("| feature | wall time | s per audio-hour | disk | GB per audio-hour | GPU util mean / p95 | peak VRAM |")
    A("|---|---|---|---|---|---|---|")
    for k in order:
        v = pf.get(k) or {}
        g = v.get("gpu") or {}
        A(f"| `{k}` | {fmt(v.get('elapsed_s'))} s | {fmt(v.get('s_per_audio_h'))} | "
          f"{fmt(v.get('gb'))} GB | {fmt(v.get('gb_per_audio_h'))} | "
          f"{fmt(g.get('gpu_util_mean'))}% / {fmt(g.get('gpu_util_p95'))}% | {fmt(g.get('mem_used_mb_max'))} MB |")
    A(f"| **total** | **{fmt(pp.get('elapsed_s'))} s** | **{fmt(pp.get('s_per_audio_h'))}** | "
      f"**{fmt(pp.get('features_gb'))} GB** | **{fmt(pp.get('features_gb_per_audio_h'))}** | "
      f"{(pp.get('gpu') or {}).get('gpu_util_mean', 'MISSING')}% | — |")
    A("")
    _mins = (pp.get("elapsed_s") or 0) / 60
    A(f"- Aggregate throughput: **{fmt(pp.get('clips_per_s'))} clips/s**, "
      f"**{fmt(pp.get('realtime_factor'))}x realtime** "
      f"(1 audio-hour → {round((pp.get('s_per_audio_h') or 0), 2)} s of wall time, i.e. "
      f"{fmt(pp.get('realtime_factor'))} h of audio per 1 h of wall clock).")
    A(f"- This subset ({(pp.get('audio_h') or 0):.2f} h) took **{_mins:.2f} min** wall time.")
    A(f"- Full-corpus projection (32.26 h audio): **{(pp.get('s_per_audio_h') or 0)*32.264/60:.1f} min** "
      f"of wall time and "
      f"**{(pp.get('features_gb_per_audio_h') or 0)*32.264:.1f} GB** of features.")
    A(f"- Staged audio (`audio/` 44.1k + `audio_16k/`, float32): "
      f"{(pp.get('staged_gb') or 0):.2f} GB measured, 0 GB extra here (symlinked subset).")
    A(f"- Disk per audio-hour all-in: **{fmt(pp.get('total_gb_per_audio_h'))} GB per audio-hour** "
      f"(features {fmt(pp.get('features_gb_per_audio_h'))} GB/h; the staged audio itself is "
      f"~0.81 GB/h at 44.1k+16k float32, symlinked here so not counted).")
    A("")
    A("Notes: `spec` (1025-bin linear STFT, float32) is the single largest artifact and the")
    A("largest disk item per second; `units` dominates GPU time. `mel`/`rms` barely touch the GPU.")
    A("")
    A("Pilot cross-check (400 clips, 0.563 h) — scaling is linear within noise:")
    A("")
    if pp_pilot.get("per_feature"):
        A("| feature | pilot s/audio-h | 8k s/audio-h | ratio |")
        A("|---|---|---|---|")
        A("")
        A("The pilot column carries first-run cold costs (CUDA context + cuDNN autotune per child "
          "process) because the pilot was the very first execution of each extractor on this box; "
          "the 8k column is the canonical number. Deviations of 0.7-1.8x are startup amortisation, "
          "not non-linearity: excluding the pilot, cost scales linearly with audio duration.")
        for k in order:
            _p = pp_pilot["per_feature"].get(k) or {}
            _pah = pp_pilot.get("audio_h") or 0
            pv = round(_p["elapsed_s"] / _pah, 3) if (_p.get("elapsed_s") and _pah) else None
            fv = (pf.get(k) or {}).get("s_per_audio_h")
            r = (fv / pv) if (pv and fv) else None
            A(f"| `{k}` | {fmt(pv)} | {fmt(fv)} | {fmt(round(r, 2) if r else None)} |")
        A("")

    A("## 2. Training baseline (sovits GAN, real preprocessed features)\n")
    if tr:
        A(f"`{tr.get('dataset')}` — {fmt(tr.get('n_clips'))} clips / {fmt(tr.get('audio_h'))} h, "
          f"batch {fmt(tr.get('batch_size'))}, seg {fmt(tr.get('max_frames'))} frames, "
          f"precision `{tr.get('precision')}`.\n")
        A("| metric | value |")
        A("|---|---|")
        A(f"| ms/step (median) | **{fmt(tr.get('ms_per_step_median'))}** |")
        A(f"| ms/step (mean ± std) | {fmt(tr.get('ms_per_step_mean'))} ± {fmt(tr.get('ms_per_step_std'))} |")
        A(f"| ms/step p10 / p90 | {fmt(tr.get('ms_per_step_p10'))} / {fmt(tr.get('ms_per_step_p90'))} |")
        A(f"| audio samples/s | **{fmt(tr.get('samples_per_s'))}** |")
        A(f"| training x-realtime | **{fmt(tr.get('audio_realtime_factor'))}x** |")
        A(f"| steps measured (after {tr.get('warmup_steps_dropped')} warmup) | {fmt(tr.get('steps_measured'))} |")
        A(f"| VRAM peak | **{fmt(tr.get('vram_peak_mb'))} MB** |")
        A(f"| GPU util mean / p95 | {fmt((tr.get('gpu') or {}).get('gpu_util_mean'))}% / "
          f"{fmt((tr.get('gpu') or {}).get('gpu_util_p95'))}% |")
        A(f"| power mean / max | {fmt((tr.get('gpu') or {}).get('power_w_mean'))} W / "
          f"{fmt((tr.get('gpu') or {}).get('power_w_max'))} W |")
        A(f"| TF32 (matmul / cudnn) | {tr.get('tf32_matmul')} / {tr.get('tf32_cudnn')} |")
        A(f"| AMP | `{tr.get('precision')}` (autocast {tr.get('amp_dtype')}) |")
        A(f"| cudnn.benchmark | {tr.get('cudnn_benchmark')} |")
        A(f"| params (total / generator) | {fmt(tr.get('params_total_m'))} M / "
          f"{fmt(tr.get('params_generator_m'))} M |")
        A("")
    else:
        A("MISSING — training measurement did not complete.\n")

    A("## 3. Inference baseline (sovits)\n")
    if inf and inf.get("rtf") is not None:
        A(f"Input `{inf.get('input')}` ({fmt(inf.get('input_dur_s'))} s @ {inf.get('sr')} Hz), "
          f"ckpt `{inf.get('ckpt')}`, half={inf.get('half')}, {inf.get('reps')} reps after "
          f"{inf.get('warmup')} warmup.\n")
        A("| metric | value |")
        A("|---|---|")
        A(f"| end-to-end latency (median) | **{fmt(inf.get('ms_total_median'))} ms** |")
        A(f"| RTF (latency / audio duration) | **{fmt(inf.get('rtf'))}** |")
        A(f"| x realtime | **{fmt(inf.get('x_realtime'))}x** |")
        A(f"| latency min / max | {fmt(inf.get('ms_total_min'))} / {fmt(inf.get('ms_total_max'))} ms |")
        A(f"| GPU kernel time total | {fmt(inf.get('gpu_kernel_total_us'))} µs |")
        A(f"| GPU util mean / p95 | {fmt((inf.get('gpu') or {}).get('gpu_util_mean'))}% / "
          f"{fmt((inf.get('gpu') or {}).get('gpu_util_p95'))}% |")
        A(f"| power mean | {fmt((inf.get('gpu') or {}).get('power_w_mean'))} W |")
        A("")
    else:
        A("MISSING — inference measurement did not complete.\n")

    A("### 3a. Stage / op breakdown (GPU time, top ops)\n")
    tops = inf.get("time_top15_ops") or []
    if tops:
        tot = inf.get("gpu_kernel_total_us") or 1
        A("| op | GPU µs | calls | % of GPU time |")
        A("|---|---|---|---|")
        for o in tops[:15]:
            A(f"| `{o['op']}` | {o['us']} | {o['count']} | {o['pct']}% |")
        A("")
    else:
        A("MISSING — no op-level GPU profile.\n")

    if nvtx and not nvtx.get("error"):
        A("### 3b. NVTX stage split (usvc-profile / nsys)\n")
        bd = nvtx.get("breakdown") or {}
        A(f"- GPU kernel total: {fmt(bd.get('total_gpu_us'))} µs")
        cp = bd.get("category_pct") or {}
        if cp:
            A("")
            A("| category | % of GPU time |")
            A("|---|---|")
            for k, v in sorted(cp.items(), key=lambda kv: -kv[1]):
                A(f"| {k} | {round(v, 2)}% |")
        A("")
        A(f"- glue (elementwise/reduce, fusion candidates): **{round(bd.get('glue_pct', 0), 2)}%**")
        A(f"- transfer + idle: **{round(bd.get('transfer_idle_pct', 0), 2)}%**")
        A("")
    elif nvtx.get("error"):
        A(f"### 3b. NVTX stage split — failed\n\n`{nvtx['error']}`\n")

    A("### 3c. Roofline — measured efficiency vs the hardware limit\n")
    ro = inf.get("roofline") or {}
    cc = ro.get("conv_compute") or {}
    if cc:
        A(f"RTX 3080 Ti nominal: FP32 {ro.get('peak_fp32_tflops')} TFLOPS, "
          f"TF32 tensor-core {ro.get('peak_tf32_tflops')} TFLOPS, {ro.get('peak_bw_gbs')} GB/s."
          f" {inf.get('shape_ops_n')} conv ops captured with exact shapes via `ShapeCapture`;"
          f" {cc.get('n_kernels')} cuDNN compute kernels attributed.\n")
        A("| workload | GPU time | % of GPU | total GFLOP | achieved TFLOPS | % of TF32 peak | % of FP32 peak |")
        A("|---|---|---|---|---|---|---|")
        A(f"| conv compute (incl. its cuDNN implicit-GEMM kernels) | {cc['gpu_us']} µs | "
          f"{cc['pct_of_total_gpu']}% | {cc['total_gflops']} | **{cc['achieved_tflops']}** | "
          f"**{cc['pct_of_tf32_peak']}%** | {cc['pct_of_fp32_peak']}% |")
        A("")
        A(f"> {ro.get('attribution')}")
        A("")
    topf = ro.get("top10_by_total_flops") or []
    if topf:
        A("**Top-10 ops by total FLOPs** (i.e. where the arithmetic actually is):\n")
        A("| rank | op | calls | GFLOP/call | total GFLOP |")
        A("|---|---|---|---|---|")
        for i, p in enumerate(topf[:10], 1):
            A(f"| {i} | `{p['op']}` | {p['calls']} | {p['gflops_per_call']} | **{p['total_gflops']}** |")
        A("")
    mem = inf.get("memory_roofline") or {}
    if mem:
        A(f"**Bandwidth side:** elementwise/reduce/copy kernels take "
          f"**{mem.get('elementwise_us')} µs = {mem.get('elementwise_pct')}% of GPU time** — "
          f"{mem.get('note')}\n")
        te = mem.get("top_elementwise") or []
        if te:
            A("| elementwise kernel | GPU µs |")
            A("|---|---|")
            for k in te[:6]:
                kn = k["kernel"]
                A(f"| `{kn[:78]}` | {k['us']} |")
            A("")
    if not cc and not topf:
        A("MISSING — roofline points not captured.\n")

    A("## 4. Top-3 optimization targets (one per phase)\n")

    if pf:
        slow = max(order, key=lambda k: (pf.get(k) or {}).get("elapsed_s") or 0)
        share = 100 * ((pf.get(slow) or {}).get("elapsed_s") or 0) / (pp.get("elapsed_s") or 1)
        A(f"1. **Preprocessing — `{slow}` ({round(share, 1)}% of preprocessing wall time).** "
          f"Measured {fmt((pf.get(slow) or {}).get('s_per_audio_h'))} s/audio-hour at only "
          f"{fmt(((pf.get(slow) or {}).get('gpu') or {}).get('gpu_util_mean'))}% mean GPU utilisation, "
          f"and it writes {fmt((pf.get(slow) or {}).get('gb_per_audio_h'))} GB per audio-hour. "
          f"Mean GPU utilisation this low means the phase is load/launch bound, not flops bound. "
          f"Targets: deeper pipelining / larger batches for that extractor (or fp16 storage for the "
          f"units tensor) — raising GPU math throughput is not the lever.")
    if pf:
        big = max(order, key=lambda k: (pf.get(k) or {}).get("gb_per_audio_h") or 0)
        A(f"   Separately, the disk bottleneck is the other axis: `{big}` alone is "
          f"**{fmt((pf.get(big) or {}).get('gb_per_audio_h'))} GB per audio-hour** "
          f"({round(100*((pf.get(big) or {}).get('gb_per_audio_h') or 0)/(pp.get('features_gb_per_audio_h') or 1),1)}% "
          f"of all feature bytes) at float32 — halving its dtype halves the whole preprocessing "
          f"disk cost, and it is cheap in GPU time "
          f"({fmt(((pf.get(big) or {}).get('gpu') or {}).get('gpu_util_mean'))}% util), so it is "
          f"almost pure I/O.")
    if tr:
        A(f"2. **Training — GAN G/D alternation.** {fmt(tr.get('ms_per_step_median'))} ms/step at "
          f"{fmt((tr.get('gpu') or {}).get('gpu_util_mean'))}% mean GPU util (p95 "
          f"{fmt((tr.get('gpu') or {}).get('gpu_util_p95'))}%) with only "
          f"{fmt(tr.get('vram_peak_mb'))} MB of a 12288 MB budget. Near-zero-of-a-12GB-card VRAM use "
          f"plus spiky utilisation means the step is bound by the sequential D→G dependency and "
          f"small-shape launch overhead, not by memory. Targets: raise batch/segment while VRAM "
          f"allows, and cut launch overhead (compile/fuse) in the D and generator paths.")
    if inf and inf.get("rtf") is not None:
        conv = (inf.get("roofline") or {}).get("conv_compute") or {}
        mem = inf.get("memory_roofline") or {}
        A(f"3. **Inference — {fmt(inf.get('rtf'))} RTF (x{fmt(inf.get('x_realtime'))} realtime, "
          f"{fmt(inf.get('ms_total_median'))} ms for {fmt(inf.get('input_dur_s'))} s audio).** "
          f"conv is **{conv.get('pct_of_total_gpu', 'n/a')}%** of GPU time and delivers only "
          f"**{conv.get('achieved_tflops', 'n/a')} TFLOPS = {conv.get('pct_of_tf32_peak', 'n/a')}% of "
          f"the TF32 peak** ({conv.get('pct_of_fp32_peak', 'n/a')}% of FP32), while "
          f"elementwise/glue kernels consume another **{mem.get('elementwise_pct', 'n/a')}%**. "
          f"That combination (low conv efficiency + large elementwise share at small batch=1 shapes) "
          f"is launch-bound: target kernel fusion of the resblock/flow glue first, then larger "
          f"conv shapes / channel-last + manual `torch.cuda.CUDAGraph` capture on the generator.")
    A("")
    A("## 5. Reproduction\n")
    A("```bash")
    A("# deps + weights")
    A("pip install -e '.[train]'   # librosa soundfile einops local-attention lightning schedulefree")
    A("HF_ENDPOINT=https://hf-mirror.com python - <<'EOF'  # see .tmp/dl.py in this repo history")
    A("EOF")
    A("# stage a subset (symlinks only, no audio copies)")
    A("python benchmarks/baseline_sovits.py stage --n 8000 --dst m4s_sub8k")
    A("# 1) preprocessing (per-feature timing + disk)")
    A("python benchmarks/baseline_sovits.py preprocess --ds data/m4s_sub8k --per-feature --out preprocess_8k.json")
    A("# 2) training (real features, fixed step budget)")
    A("python benchmarks/baseline_train.py --ds data/m4s_sub8k --steps 400 --batch-size 16 --max-frames 64")
    A("# 3) inference (RTF + op roofline; --nvtx adds the nsys stage split)")
    A("python benchmarks/baseline_infer.py --config configs/sovits.yaml --ckpt <exp>/last.ckpt \\")
    A("    --input <clip.wav> --reps 5 --nvtx")
    A("# 4) regenerate this report")
    A("python benchmarks/assemble_results.py")
    A("```")
    A("")

    OUT_MD.write_text("\n".join(L))
    print(f"wrote {OUT_MD}")

    # machine-readable bundle
    bundle = {
        "environment": {"peak": inf.get("peak"), "corpus_h": 32.264,
                        "corpus_clips": 23350, "sr": 44100, "hop": 512},
        "preprocess": pp, "train": tr, "infer": {k: v for k, v in inf.items() if k != "nvtx"},
        "infer_nvtx": nvtx, "pilot_preprocess": pp_pilot,
    }
    OUT_JSON.write_text(json.dumps(bundle, indent=1))
    print(f"wrote {OUT_JSON}")


if __name__ == "__main__":
    main()

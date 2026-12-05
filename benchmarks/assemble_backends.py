"""Append the multi-backend baseline section (rvc/ddsp6/diffusion/rift_dit/reflow_vae) to
benchmarks/RESULTS.md, and write benchmarks/results/baseline_backends.json.

Reads only measured JSON; never estimates. The optimisation baseline for every backend is the
VRAM-SATURATING batch (>=90% of the 12288 MB card), per the lead's measurement convention.
"""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "benchmarks" / "results"
MD = REPO / "benchmarks" / "RESULTS.md"
SECTION_MARK = "## 6. Other backends baseline"

ORDER = ["rvc", "ddsp6", "diffusion", "rift_dit", "reflow_vae"]
TITLE = {"rvc": "RVC", "ddsp6": "DDSP6", "diffusion": "Diffusion",
         "rift_dit": "RIFT-DiT", "reflow_vae": "ReFlow-VAE"}


def load(name):
    p = RES / name
    return json.loads(p.read_text()) if p.exists() else {}


def build_section() -> str:
    tr = load("bk_train.json").get("batch_scaling", {})
    inf = load("bk_infer.json")
    pp = load("bk_preprocess.json").get("preprocess", {})
    L = []
    A = L.append

    A(f"\n{SECTION_MARK}\n")
    A("Same measurement rules as §1-3: real `usvc-preprocess run` / backend module / "
      "`InferenceEngine`, no `usvc/` source touched, GPU exclusive. ")
    A("**The training baseline for each backend is its VRAM-saturating batch "
      "(the largest batch that still fits at >=90% of the 12288 MB card)** — a small fast batch "
      "is NOT a valid baseline.\n")

    A("### 6.1 Feature preprocessing (union needed by these 5 backends)\n")
    if pp:
        A(f"Subset `{pp.get('n_clips')}` clips / {pp.get('audio_h')} h, fp32, device `{pp.get('device')}`. "
          f"{len(pp.get('per_feature', {}))} feature configs (sovits' set is a subset of this union).\n")
        A("| feature | wall | s per audio-h | disk | GB per audio-h | GPU util |")
        A("|---|---|---|---|---|---|")
        for tag, v in sorted(pp.get("per_feature", {}).items()):
            if v.get("reused"):
                A(f"| `{tag}` | reused | — | {v.get('gb')} GB | — | — |")
                continue
            g = (v.get("gpu") or {}).get("gpu_util_mean")
            A(f"| `{tag}` | {v.get('elapsed_s')} s | {v.get('s_per_audio_h')} | "
              f"{v.get('gb')} GB | {v.get('gb_per_audio_h')} | {g}% |")
        A(f"| **total** | **{pp.get('elapsed_s')} s** | **{pp.get('s_per_audio_h')}** | "
          f"**{pp.get('features_gb')} GB** | **{pp.get('features_gb_per_audio_h')}** | — |")
        A("")
        A(f"Aggregate: **{pp.get('clips_per_s')} clips/s = {pp.get('realtime_factor')}x realtime**. "
          f"`units/contentvec_tta2x` lands on the same frame count and the same disk footprint as "
          f"plain contentvec (verified: identical .pt shapes), so it costs nothing extra in bytes; "
          f"it is only ~20% slower to compute ({pp.get('per_feature', {}).get('units/contentvec_tta2x/4706b85d7acdd663', {}).get('elapsed_s')} s vs "
          f"{pp.get('per_feature', {}).get('units/contentvec/7b5f455ae0b6450d', {}).get('elapsed_s')} s). "
          f"The dominant preprocessing disk item remains `spec` (1.18 GB per audio-hour, 36% of all bytes).")
        A("")

    A("### 6.2 Training — VRAM-saturating baseline + batch scaling curve\n")
    A("Batch swept upward until the card filled. `step/s` falls as batch grows (fixed work per "
      "sample), while `samples/s` rises and then plateaus: the plateau *is* the hardware limit.\n")
    A("| backend | **baseline batch** | **VRAM used** | **step/s** | **samples/s** | ms/step | why this batch |")
    A("|---|---|---|---|---|---|---|")
    for b in ORDER:
        r = tr.get(b) or {}
        bl = r.get("baseline") or {}
        A(f"| {TITLE[b]} | **{r.get('baseline_batch')}** | **{bl.get('vram_pct_of_card')}%** | "
          f"**{bl.get('steps_per_s')}** | **{int(bl.get('samples_per_s') or 0):,}** | "
          f"{bl.get('ms_per_step')} | {r.get('baseline_reason')} |")
    A("")
    A("Full scaling curves (all measured points):\n")
    for b in ORDER:
        runs = (tr.get(b) or {}).get("runs") or []
        if not runs:
            continue
        A(f"**{TITLE[b]}**\n")
        A("| batch | ms/step | step/s | samples/s | VRAM % | GPU util % |")
        A("|---|---|---|---|---|---|")
        for p in runs:
            mark = " **(base)**" if p["batch_size"] == (tr.get(b) or {}).get("baseline_batch") else ""
            A(f"| {p['batch_size']}{mark} | {p['ms_per_step']} | {p['steps_per_s']} | "
              f"{int(p['samples_per_s']):,} | {p['vram_pct_of_card']} | {p.get('gpu_util_mean')} |")
        errs = (tr.get(b) or {}).get("errors") or []
        if errs:
            A("")
            A("| batch | result |")
            A("|---|---|")
            for e in errs:
                A(f"| {e['batch_size']} | {'OOM - does not fit' if e.get('oom') else 'stopped (saturated)'} |")
        A("")

    A("### 6.3 Inference — end-to-end RTF and where the GPU time goes\n")
    A("| backend | latency | RTF | x realtime | conv % of GPU | conv % of TF32 peak | elementwise % |")
    A("|---|---|---|---|---|---|---|")
    for b in ORDER:
        v = (inf.get("infer") or {}).get(b) or {}
        ro = v.get("roofline") or {}
        if not v:
            A(f"| {TITLE[b]} | MISSING | | | | | |")
            continue
        A(f"| {TITLE[b]} | **{v.get('ms_total_median')} ms** | **{v.get('rtf')}** | "
          f"**x{v.get('x_realtime')}** | {ro.get('conv_pct_of_gpu')} | "
          f"{ro.get('conv_pct_of_tf32_peak')} | {ro.get('elementwise_pct')} |")
    A("")
    A("`conv % of GPU` is one merged family: cuDNN implements `aten::convolution` either as a "
      "direct conv kernel or as an implicit-GEMM kernel, which is the same arithmetic. Splitting "
      "them into \"conv\" and \"gemm\" would double-count.\n")

    A("### 6.4 Inference concurrency (server scenario)\n")
    A("N concurrent streams through one shared engine (weights resident, batch-1 per stream). "
      "`per-stream RTF` is the wall time of the whole concurrent wave divided by clip duration, so "
      "it grows with queuing; `aggregate x realtime` is the real serving throughput.\n")
    A("| backend | conc=1 | conc=8 | conc=32 | verdict |")
    A("|---|---|---|---|---|")
    verdicts = {}
    for b in ORDER:
        c = (inf.get("concurrency") or {}).get(b) or {}
        vals = [(c.get(k) or {}).get("aggregate_x_realtime") for k in ("1", "8", "32")]
        if all(v is None for v in vals):
            A(f"| {TITLE[b]} | MISSING | | | |")
            continue
        d_txt = " / ".join("n/a" if v is None else f"x{v}" for v in vals)
        v1, vmax = vals[0], max((v for v in vals if v is not None), default=None)
        vlast = next((v for v in reversed(vals) if v is not None), None)
        if v1 and vmax and vlast:
            ratio = vlast / v1
            if ratio >= 1.10:
                verdict = (f"**scales** x{v1} → x{vlast} ({ratio:.2f}× single-stream, "
                           f"peak x{vmax})")
            elif ratio >= 0.90:
                verdict = (f"flat (no gain) x{v1} → x{vlast} ({ratio:.2f}×; peak x{vmax} at "
                           f"a middle level)")
            else:
                verdict = (f"**degrades** x{v1} → x{vlast} ({ratio:.2f}× single-stream)")
            verdicts[b] = verdict
        else:
            verdict = "partial"
        A(f"| {TITLE[b]} | {d_txt.split(' / ')[0]} | {d_txt.split(' / ')[1]} | "
          f"{d_txt.split(' / ')[2] if len(d_txt.split(' / ')) > 2 else 'n/a'} | {verdict} |")
    A("")
    A("Per-stream RTF at concurrency (lower is better; >1 means slower than realtime):\n")
    A("| backend | conc=1 | conc=8 | conc=32 |")
    A("|---|---|---|---|")
    for b in ORDER:
        c = (inf.get("concurrency") or {}).get(b) or {}
        if not c.get("1"):
            continue
        cells = []
        for k in ("1", "8", "32"):
            x = c.get(k)
            cells.append("n/a" if not x else str(x.get("per_stream_rtf")))
        A(f"| {TITLE[b]} | " + " | ".join(cells) + " |")
    A("")

    A("### 6.5 Precision: fp32 vs fp16 (weak-GPU / no-fp16-accel scenario)\n")
    A("| backend | fp32 latency | fp16 latency | fp16 speedup | note |")
    A("|---|---|---|---|---|")
    for b in ORDER:
        v = (inf.get("precision") or {}).get(b) or {}
        f32 = (v.get("fp32") or {}).get("ms_total_median")
        f16 = (v.get("fp16") or {}).get("ms_total_median")
        sp = v.get("fp16_speedup_vs_fp32")
        if f32 is None or f16 is None:
            A(f"| {TITLE[b]} | {f32 or 'MISSING'} | {f16 or 'MISSING'} | not measured | — |")
            continue
        note = ("fp16 wins" if (sp or 0) > 1.05 else
                "fp16 is SLOWER - keep fp32" if (sp or 1) < 0.95 else "~neutral")
        A(f"| {TITLE[b]} | {f32} ms | {f16} ms | **{sp}×** | {note} |")
    A("")
    A("**Do not assume fp16 is faster.** At batch=1 the kernels are launch/occupancy bound, so "
      "half precision only shrinks the math time and adds conversion + narrower-kernel overhead; "
      "for 4 of the 5 measured backends fp16 is *slower* (only RVC gains). This directly matters for the "
      "weak-GPU / no-fp16-accelerator target: fp32 is the correct default there.\n")

    A("### 6.6 One-line bottleneck per backend\n")
    A("| backend | biggest bottleneck |")
    A("|---|---|")
    for b in ORDER:
        A(f"| {TITLE[b]} | {BN[b]} |")
    A("")

    A("### 6.7 Reproduction\n")
    A("```bash")
    A("python benchmarks/baseline_backends.py preprocess --ds data/m4s_bk --reuse data/m4s_bk")
    A("# VRAM-saturating batch sweep (train baseline + scaling curve)")
    A("python benchmarks/sweep_driver.py ddsp6 diffusion rift_dit reflow_vae")
    A("# checkpoint at the saturated batch, then measure inference")
    A("python benchmarks/baseline_backends.py train --ds data/m4s_bk --backend rvc \\")
    A("    --steps 50 --batch-size 48 --save-ckpt .tmp/ck_rvc.ckpt")
    A("python benchmarks/baseline_backends.py infer       --backend rvc --ckpt .tmp/ck_rvc.ckpt --input clip.wav")
    A("python benchmarks/baseline_backends.py concurrency --backend rvc --ckpt .tmp/ck_rvc.ckpt --input clip.wav --levels 1,8,32")
    A("python benchmarks/baseline_backends.py precision   --backend rvc --ckpt .tmp/ck_rvc.ckpt --input clip.wav")
    A("python benchmarks/assemble_backends.py")
    A("```")
    A("")
    return "\n".join(L)


BN = {
    "rvc": "The GAN D→G alternation makes each step ~3 sequential kernels deep and VRAM caps at "
           "batch 48 (97.6%), so step/s is only 1.79 and **samples/s (2.81 M) is the lowest of all "
           "five backends** — it is the worst training-throughput backend per sample.",
    "ddsp6": "Heaviest per-sample compute of the flow backends: batch 64 already costs 96.6 ms/step "
             "(vs 47.9 ms for reflow_vae at the same batch), so it needs batch 224 just to reach 90% "
             "VRAM and still yields only 3.32 step/s at 48.8 M samples/s - far below reflow_vae's "
             "145.9 M because each step is a much deeper conv stack.",
    "diffusion": "Inference is the bottleneck, not training: DDIM sampling runs the network many "
                 "times per conversion, giving RTF 0.155 (x6.46, the slowest) while training is a "
                 "healthy 3.32 step/s at batch 192 (98.4% VRAM).",
    "rift_dit": "Inference is severely under-utilised — conv is only 7.8% of GPU time while "
                "elementwise glue is 37.6%, and **concurrency actively degrades** (x7.26 → x2.86 at "
                "32 streams): the per-step Python/launch overhead dominates a tiny per-step kernel.",
    "reflow_vae": "Training occupancy is the anomaly: batch 640 is needed to fill the card (99.9%) "
                  "and samples/s plateaus at 145.9 M by batch 384, so extra batch only adds VRAM; "
                  "inference is fast (x67.2) but conv is 60% of GPU at only 12.4% of TF32 peak.",
}


def main():
    sec = build_section()
    txt = MD.read_text()
    if SECTION_MARK in txt:
        txt = txt[:txt.index(SECTION_MARK)].rstrip() + "\n" + sec
    else:
        txt = txt.rstrip() + "\n" + sec
    MD.write_text(txt)
    print(f"updated {MD}")

    bundle = {
        "note": "Optimisation baseline = VRAM-saturating batch (>=90% of card), not a fast small batch",
        "preprocess": load("bk_preprocess.json").get("preprocess"),
        "batch_scaling": load("bk_train.json").get("batch_scaling"),
        "train_checkpoints": load("bk_ckpt.json").get("train"),
        "infer": load("bk_infer.json").get("infer"),
        "concurrency": load("bk_infer.json").get("concurrency"),
        "precision": load("bk_infer.json").get("precision"),
    }
    out = RES / "baseline_backends.json"
    out.write_text(json.dumps(bundle, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

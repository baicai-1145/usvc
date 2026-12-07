"""Bench + correctness for the chunk-parallel vocoder (sine source computed once)."""
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def main():
    torch.set_num_threads(2)
    from usvc.infer._cpu_chunk import parallel_vocoder, shutdown_pools
    from usvc.nn.vocoder.nsf_hifigan import NSFHiFiGAN

    vdir = REPO / "pretrained" / "nsf_hifigan"
    voc = NSFHiFiGAN(vdir / "config.json", vdir / "model.ckpt", device="cpu", is_half=False)
    gen = voc.generator
    gen._use_cl = True
    torch.manual_seed(0)
    T = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    mel = torch.randn(1, T, 128)
    f0 = torch.rand(1, T) * 200 + 100
    with torch.inference_mode():
        ref = voc.infer(mel, f0)[0, 0].numpy()
    print(f"ref {ref.shape}", flush=True)
    for ovl in (8, 16, 32):
        w = parallel_vocoder(mel, f0, vocoder_dir=str(vdir), nchunks=3, threads=2,
                             overlap=ovl, gen=gen)[0, 0].numpy()
        n = min(len(ref), len(w))
        print(f"overlap={ovl}: {len(w)} vs {len(ref)} "
              f"maxdiff {np.abs(ref[:n] - w[:n]).max():.3e}", flush=True)
    for _ in range(2):
        with torch.inference_mode():
            voc.infer(mel, f0)
    t0 = time.perf_counter()
    for _ in range(3):
        with torch.inference_mode():
            voc.infer(mel, f0)
    base = (time.perf_counter() - t0) / 3 * 1000
    print(f"serial t2 {base:.0f}ms", flush=True)
    for nt in (1, 6):
        torch.set_num_threads(nt)
        for _ in range(1):
            with torch.inference_mode():
                voc.infer(mel, f0)
        t0 = time.perf_counter()
        for _ in range(3):
            with torch.inference_mode():
                voc.infer(mel, f0)
        print(f"serial t{nt} {(time.perf_counter() - t0) / 3 * 1000:.0f}ms", flush=True)
    torch.set_num_threads(1)
    for nch, thr in ((2, 3), (3, 2), (4, 2), (6, 1)):
        parallel_vocoder(mel, f0, vocoder_dir=str(vdir), nchunks=nch, threads=thr,
                         overlap=16, gen=gen)
        t0 = time.perf_counter()
        for _ in range(3):
            parallel_vocoder(mel, f0, vocoder_dir=str(vdir), nchunks=nch, threads=thr,
                             overlap=16, gen=gen)
        par = (time.perf_counter() - t0) / 3 * 1000
        print(f"{nch}x{thr}t {par:.0f}ms -> {base / par:.2f}x vs serial-t2", flush=True)
    shutdown_pools()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()

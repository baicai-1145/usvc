"""Serial CPU measurement driver: training (7 backends) -> inference (6 backends) -> quality gate.
Everything runs strictly serially on CPU with CUDA hidden; results land in .tmp/*.json.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "benchmarks"))

OUT = REPO / ".tmp"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    import torch
    torch.set_num_threads(3)

    # ---- 1. optimized training: 7 backends, threads=3, num_workers=0, fp32 ----
    from bench_cpu_train import train_cpu, BACKENDS
    train = {}
    for b in BACKENDS:
        try:
            r = train_cpu(b, "data/cpu_sub400", 8, 4, 64, "32-true", 0, warmup=2,
                          backend_opts_extra=None)
            train[b] = r
            log(f"train {b}: {r['ms_per_step_median']} ms/step x{r['x_realtime']:.4f} nan_free={r['losses_nan_free']}")
        except Exception as e:
            train[b] = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
            log(f"train {b}: FAIL {type(e).__name__}")
        json.dump(train, open(OUT / "train_opt.json", "w"), indent=2)

    # ---- 2. clean inference benchmark (threads=2 via engine default) ----
    torch.set_num_threads(2)
    from bench_cpu_infer import infer_cpu, INFER_BACKENDS
    import tempfile, shutil
    tmp = Path(tempfile.mkdtemp(prefix="usvc_inf_suite_"))
    infer = {}
    for b in INFER_BACKENDS:
        try:
            r = infer_cpu(b, tmp, reps=3, warmup=1)
            infer[b] = r
            log(f"infer {b}: RTF {r['rtf']} x{r['x_realtime']}")
        except Exception as e:
            infer[b] = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
            log(f"infer {b}: FAIL {type(e).__name__}")
        json.dump(infer, open(OUT / "infer_clean.json", "w"), indent=2)
    shutil.rmtree(tmp, ignore_errors=True)

    # ---- 3. CPU inference quality gate (child processes, serial) ----
    log("quality gate starting")
    qlog = OUT / "quality_gate.log"
    with open(qlog, "w") as f:
        rc = subprocess.run([sys.executable, str(REPO / "benchmarks" / "verify_cpu_infer_quality.py")],
                            stdout=f, stderr=subprocess.STDOUT).returncode
    log(f"quality gate rc={rc} (see {qlog})")

    log("SUITE DONE")


if __name__ == "__main__":
    main()

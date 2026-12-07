"""End-to-end quality gate: train sovits a few hundred steps on packed features,
record the loss trajectory, compare with the baseline reference trajectory.

The reference trajectory (fp32 scattered features, same seed/steps/config) is
recorded once into benchmarks/results/train_loss_baseline.json; this script
can (re)produce it with --reference data/m4s_sub8k_legacy.

Usage:
  python benchmarks/bench_train_compare.py run --ds <dataset> --out <json> [--steps 300]
  python benchmarks/bench_train_compare.py compare --packed <json> --reference <json>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def run_train(ds: str, steps: int, batch_size: int, max_frames: int, out_path: str, backend_opts=None,
              config: str = "sovits.yaml", precision: str = "bf16-mixed"):
    import lightning.pytorch as pl
    from lightning.pytorch.callbacks import Callback

    import torch

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    from usvc.backends import get_backend
    from usvc.data.meta import load_meta
    from usvc.train._resolvers import resolve_feature_hashes
    from usvc.train.config import TrainConfig
    from usvc.train.dataset import svc_collate

    REPO = Path(__file__).resolve().parents[1]
    cfg = TrainConfig.from_yaml(REPO / "configs" / config)
    cfg.dataset_dir = ds
    cfg.batch_size = batch_size
    cfg.max_frames = max_frames
    cfg.precision = precision
    cfg.num_workers = 4
    cfg.max_steps = steps
    cfg.max_epochs = None
    cfg.val_interval = 10**9
    cfg.save_interval = 10**9
    cfg.limit_val_batches = 0
    cfg.exp_dir = str(REPO / ".tmp" / "exp_cmp")
    if backend_opts:
        cfg.backend_opts.update(backend_opts)

    pl.seed_everything(42, workers=True)

    backend = get_backend(cfg.backend)()
    meta = load_meta(cfg.dataset_dir)
    want = backend.feature_spec(dict(cfg.backend_opts or {}))
    units_kind = want.units.params.get("kind", "contentvec") if want.units else None
    cfg.feature_hashes = resolve_feature_hashes(meta, want, units_kind)

    ds_train = backend.build_dataset(cfg.dataset_dir, "train", cfg.feature_hashes)
    ds_train.max_frames = cfg.max_frames
    wk = want.units.params.get("kind") if want.units else None
    if wk and getattr(ds_train, "encoder_kind", wk) != wk:
        ds_train.encoder_kind = wk
        ds_train._units_dir = ds_train.dataset_dir / "units" / wk / cfg.feature_hashes.get("units", "")

    from torch.utils.data import DataLoader
    dl = DataLoader(ds_train, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers,
                    persistent_workers=cfg.num_workers > 0, collate_fn=svc_collate,
                    drop_last=True, pin_memory=True)
    module = backend.build_module(cfg)

    losses = {"gen": [], "disc": [], "step": []}

    class LossLogger(Callback):
        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            if batch_idx % 10 == 0:
                gen = disc = None
                if isinstance(outputs, dict):
                    for k in ("gen_loss", "loss_gen", "g_loss"):
                        if k in outputs:
                            gen = float(outputs[k]); break
                    for k in ("disc_loss", "loss_disc", "d_loss"):
                        if k in outputs:
                            disc = float(outputs[k]); break
                losses["step"].append(batch_idx)
                losses["gen"].append(gen)
                losses["disc"].append(disc)
                for k, v in (pl_module.trainer.logged_metrics or {}).items():
                    pass

    # fallback: capture from trainer logged metrics each N steps
    class MetricGrab(Callback):
        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            if batch_idx % 10 == 0:
                m = {k: float(v) for k, v in trainer.callback_metrics.items() if torch.is_tensor(v)}
                if m:
                    losses.setdefault("metrics", []).append({"step": batch_idx, **m})

    trainer = pl.Trainer(max_steps=steps, accelerator="gpu", devices=1, precision=cfg.precision,
                         callbacks=[LossLogger(), MetricGrab()], enable_checkpointing=False,
                         logger=False, enable_progress_bar=False, limit_val_batches=0,
                         num_sanity_val_steps=0)
    t0 = time.perf_counter()
    trainer.fit(module, train_dataloaders=dl)
    dt = time.perf_counter() - t0
    out = {"dataset": ds, "steps": steps, "wall_s": dt, "losses": losses}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(out, indent=1))
    print(json.dumps({"wall_s": dt, "steps": steps, "n_loss_points": len(losses["step"])}))


def compare(packed_path, ref_path):
    a = json.loads(Path(packed_path).read_text())
    b = json.loads(Path(ref_path).read_text())
    res = {"packed": packed_path, "reference": ref_path}
    for key in ("metrics",):
        am = a["losses"].get("metrics", [])
        bm = b["losses"].get("metrics", [])
        if not am or not bm:
            res["error"] = "missing metrics series"
            continue
        keys = sorted(set.intersection(*[set(m.keys()) - {"step"} for m in am[:1]], *[set(m.keys()) - {"step"} for m in bm[:1]])) if am and bm else []
        rows = {}
        for k in keys:
            av = [m.get(k) for m in am if m.get(k) is not None]
            bv = [m.get(k) for m in bm if m.get(k) is not None]
            n = min(len(av), len(bv))
            if n < 5:
                continue
            # compare means over thirds of training
            t = n // 3
            rows[k] = {
                "n": n,
                "packed_first_third": sum(av[:t]) / t, "ref_first_third": sum(bv[:t]) / t,
                "packed_last_third": sum(av[-t:]) / t, "ref_last_third": sum(bv[-t:]) / t,
                "packed_last": av[-1], "ref_last": bv[-1],
            }
        res["series"] = rows
    print(json.dumps(res, indent=1))
    return res


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("run")
    pr.add_argument("--ds", required=True)
    pr.add_argument("--out", required=True)
    pr.add_argument("--steps", type=int, default=300)
    pr.add_argument("--batch-size", type=int, default=16)
    pr.add_argument("--max-frames", type=int, default=64)
    pr.add_argument("--backend-opts", default=None)
    pr.add_argument("--config", default="sovits.yaml")
    pr.add_argument("--precision", default="bf16-mixed")
    import json as _json
    pr.set_defaults(func=lambda a: run_train(a.ds, a.steps, a.batch_size, a.max_frames, a.out, backend_opts=_json.loads(a.backend_opts) if a.backend_opts else None, config=a.config, precision=a.precision))
    pc = sub.add_parser("compare")
    pc.add_argument("--packed", required=True)
    pc.add_argument("--reference", required=True)
    pc.set_defaults(func=lambda a: compare(a.packed, a.reference))
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

"""Phase-1 online feature wiring for backend modules (see usvc/features/online.py).

Modules call fill_online(batch) at the top of forward_loss/forward_generator and
sample(); it is a no-op when the packed dataset still stores the features
(legacy layout) or when the wav is unavailable.
"""
from __future__ import annotations

from ..data.meta import load_meta
from ..features.online import fill_online_batch


def dataset_grid(cfg) -> tuple[int, int]:
    """(hop, sr) of the DATASET (meta.json) — the offline features were extracted on
    this grid regardless of backend-internal sample rates (RVC models run at 48k
    internally while the dataset hop is 512@44.1k)."""
    try:
        meta = load_meta(cfg.dataset_dir)
        return int(meta.hop), int(meta.sr)
    except Exception:
        return 512, 44100


def fill_online(batch, cfg, *, spec=None, mel=None, rms_win=None, channels_first=False):
    if getattr(batch, "mel", None) is not None and getattr(batch, "rms", None) is not None:
        return batch
    hop, sr = dataset_grid(cfg)
    return fill_online_batch(batch, hop=hop, sr=sr, spec=spec, mel=mel,
                             rms_win=rms_win, channels_first=channels_first)

"""OpenVINO CPU inference backend for exported encoder/vocoder graphs (Phase CPU-v3 R1).

Xeon Gold 6248 evidence (B=1, T=80000, fp32):
  contentvec: torch t6 516ms / ORT t6 365ms / OpenVINO t6 448ms,
              torch t2 562ms / OV t2 486ms; B=8 (preprocess batch):
              torch t6 2646ms / OV t6 2422ms. fp32 runtimes are within 5-15% of
              each other — torch/oneDNN convs are already near-optimal, and the
              NNCF int8 path is the only remaining big conv lever (R2).

This module exists so exported .onnx/.xml graphs are shared process-wide with
lru-cached compile+infer-request pools keyed by (model, nthreads). Anything
falling back to torch must go through the caller — this file never silently
changes numerics: outputs are validated to fp32 parity at integration time
(contentvec maxdiff ~4e-4 fp32, cosine 1.0000).

Windows-safe: pure pip wheels (openvino/onnxruntime), zero torch.compile.
"""
from __future__ import annotations

import os
import threading

import numpy as np

_OV = None
_OV_ERR = None
_CACHE: dict = {}
_LOCK = threading.Lock()


def openvino_core():
    """Shared ov.Core (None when openvino is not installed)."""
    global _OV, _OV_ERR
    if _OV is not None or _OV_ERR is not None:
        return _OV
    try:
        import openvino as ov  # noqa: F401
        _OV = ov.Core()
    except Exception as e:
        _OV_ERR = str(e)
        _OV = None
    return _OV


def compile_cached(model_path: str, nthreads: int, device: str = "CPU"):
    """compile_model + one shared infer request per (path, nthreads).

    Infer requests are stateful buffers — serializing callers is the caller's
    job when shared across threads; in practice preprocessing workers are
    process-isolated and inference is single-threaded, so one request suffices.
    """
    key = (str(model_path), int(nthreads), device)
    with _LOCK:
        hit = _CACHE.get(key)
        if hit is not None:
            return hit
    core = openvino_core()
    if core is None:
        raise RuntimeError(f"openvino unavailable: {_OV_ERR}")
    cm = core.compile_model(core.read_model(model_path), device,
                            {"INFERENCE_NUM_THREADS": int(nthreads)})
    req = cm.create_infer_request()
    entry = (cm, req)
    with _LOCK:
        _CACHE[key] = entry
    return entry


def infer(cm_req, inputs):
    """inputs: numpy array or list of numpy arrays -> list of output arrays."""
    cm, req = cm_req
    res = req.infer(inputs)
    return [res[o] for o in cm.outputs]


def has_openvino() -> bool:
    return openvino_core() is not None

"""Export usvc CPU inference graphs to ONNX/OpenVINO artifacts (Phase CPU-v3 R1).

Artifacts land in ``pretrained/onnx_cpu/`` (shared by preprocessing workers and the
inference engine). Export is weight-frozen fp32; numerics are validated against the
torch reference at integration time, never assumed.

Models covered:
  - contentvec_masked.onnx: ContentVec layer-12 encode with the attention mask built
    inside the graph (inputs: wav [B,1,T], lengths [B] int64) — production packed-path
    batched semantics; used by CPU preprocessing + inference feature extraction.
  - vocoder_nsf.onnx: NSF-HiFiGAN generator (mel [B,T,128], f0 [B,T] -> wav).

Usage:
    CUDA_VISIBLE_DEVICES="" python benchmarks/export_cpu_onnx.py [--force]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

OUT_DIR = REPO / "pretrained" / "onnx_cpu"


def export_contentvec(force=False) -> Path:
    out = OUT_DIR / "contentvec_masked.onnx"
    if out.exists() and not force:
        return out
    from usvc.data.feature_config import FeatureConfig
    from usvc.features.units import UnitsExtractor

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p = {"kind": "contentvec", "layer": 12, "sr_in": 16000, "hop_native": 320,
         "align_mode": "gather", "model_ckpt": "pretrained/contentvec/pytorch_model.bin"}
    ex = UnitsExtractor(FeatureConfig("units", p), 44100, 512, device="cpu", dtype="fp32")
    model = ex.model
    from torch.nn.utils.parametrize import remove_parametrizations
    for m in model.modules():
        if hasattr(m, "parametrizations") and "weight" in getattr(m, "parametrizations", {}):
            remove_parametrizations(m, "weight", leave_parametrized=True)

    class CVM(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x, audio_lengths):
            return self.m.encode(x, layer=12, audio_lengths=audio_lengths)

    cv = CVM(model).eval()
    x = torch.randn(2, 1, 32000)
    lens = torch.tensor([32000, 30000], dtype=torch.long)
    torch.onnx.export(
        cv, (x, lens), str(out),
        input_names=["wav", "lengths"], output_names=["hidden"],
        dynamic_axes={"wav": {0: "batch", 2: "time"}, "lengths": {0: "batch"},
                      "hidden": {0: "batch", 1: "frames"}},
        opset_version=17)
    print(f"exported {out}")
    return out


def export_vocoder(force=False) -> Path:
    out = OUT_DIR / "vocoder_nsf.onnx"
    if out.exists() and not force:
        return out
    from usvc.nn.vocoder.nsf_hifigan import NSFHiFiGAN

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    vdir = REPO / "pretrained" / "nsf_hifigan"
    voc = NSFHiFiGAN(vdir / "config.json", vdir / "model.ckpt", device="cpu", is_half=False)
    gen = voc.generator

    class Wrap(torch.nn.Module):
        def __init__(self, g):
            super().__init__()
            self.g = g

        def forward(self, mel, f0):
            return self.g(mel.transpose(1, 2), f0)

    w = Wrap(gen).eval()
    mel = torch.randn(1, 172, 128)
    f0 = torch.rand(1, 172) * 200 + 100
    torch.onnx.export(
        w, (mel, f0), str(out),
        input_names=["mel", "f0"], output_names=["wav"],
        dynamic_axes={"mel": {0: "batch", 1: "frames"}, "f0": {0: "batch", 1: "frames"},
                      "wav": {0: "batch", 2: "samples"}},
        opset_version=17)
    print(f"exported {out}")
    return out


def export_fcpe(force=False) -> Path:
    """FCPE conformer + local_argmax decoder (mel -> f0).

    The full FCPE chain is NOT traceable: its wav2mel front-end calls ``.numpy()``
    ("unsupported for tensor subclasses"). So only the expensive conformer is exported;
    mel extraction stays in torch (it is the cheap part). Integration contract: the caller
    feeds mels [B, T, C] float32 and receives f0 [B, T, 1], exactly the shape
    InferCFNaiveMelPE.forward produces for key_shifts=[0].
    """
    out = OUT_DIR / "fcpe_conformer.onnx"
    if out.exists() and not force:
        return out
    sys.path.insert(0, str(REPO / "benchmarks"))
    from baseline_backends import required_union

    from usvc.data.feature_config import FeatureConfig
    from usvc.features.f0 import F0Extractor

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fc = next(v for v in required_union().values() if v.kind == "f0")
    ex = F0Extractor(fc, 44100, 512, device="cpu", dtype="fp32")
    m = ex.fcpe

    class ModelOnly(torch.nn.Module):
        def __init__(self, mm, dec, thr):
            super().__init__()
            self.m, self.dec, self.thr = mm, dec, thr

        def forward(self, mel):
            return self.m.model.infer(mel, decoder=self.dec, threshold=self.thr)

    mod = ModelOnly(m, ex.fcpe_decoder, ex.fcpe_threshold).eval()
    mel = torch.randn(1, 200, int(m.get_mel_config()["num_mels"]))
    torch.onnx.export(mod, (mel,), str(out), input_names=["mel"], output_names=["f0"],
                      dynamic_axes={"mel": {0: "batch", 1: "frames"},
                                    "f0": {0: "batch", 1: "frames"}}, opset_version=18)
    print(f"exported {out}")
    return out


def main():
    force = "--force" in sys.argv
    export_contentvec(force)
    export_vocoder(force)
    export_fcpe(force)


if __name__ == "__main__":
    main()

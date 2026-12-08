"""Units (content encoder) extractor (DSP-001 §4.4): HubertSoft (256-d) or
ContentVec (768-d) via pure-torch Hubert; gather-aligned to dataset hop frames
(floor mapping = so-vits repeat_expand_2d_left)."""
from __future__ import annotations

import torch

from ..io.audio import frame_len_for


def _ov_infer_first(cm_req, inputs):
    cm, req = cm_req
    return req.infer(inputs)[cm.outputs[0]]
from ..data.feature_config import FeatureConfig
from .cvec.hubert_torch import HubertSoft

_HUBERT_CACHE = {}


class UnitsExtractor:
    _DTYPE_MAP = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}

    def __init__(self, fc, sr, hop, device="cpu", *, dtype="fp32", skip_model=False):
        assert fc.kind == "units"
        p = fc.params
        self.fc, self.sr, self.hop, self.device = fc, sr, hop, device
        self.dtype = self._DTYPE_MAP.get(dtype, torch.float32)
        self.enc_kind = p["kind"]  # hubertsoft | contentvec | contentvec_tta2x | contentvec_proj
        self.layer = int(p.get("layer", 12))
        self.use_proj = p.get("proj", "none") == "final_proj"
        self.tta_2x = bool(p.get("tta_2x", False))
        self.sr_in, self.hop_native = int(p.get("sr_in", 16000)), int(p.get("hop_native", 320))
        self.align_mode = p.get("align_mode", "gather")
        from ..hub import ensure_pretrained
        self.ckpt = ensure_pretrained(p["model_ckpt"])
        # skip_model: joint-group workers only ever drive ONE extractor's model (see
        # extract_units_group); the other extractor is purely an alignment-parameter
        # carrier. Loading it anyway costs 2 copies of the ~380MB contentvec weights
        # per worker (plus the deepcopy master) — on 15-GiB many-core boxes that RAM
        # decides how many workers can exist at all. None of the alignment/params
        # accessors touch .model, so a bare carrier is safe.
        # Lazy weights: when the OpenVINO path serves the encoder, the torch weights
        # are pure dead RSS (~380 MB/worker on contentvec). They are only materialised
        # on the first .model access, which is exactly the torch-fallback condition.
        self._model_obj = None
        self._weights_lazy = not skip_model
        if skip_model:
            self._weights_lazy = False

    @property
    def model(self):
        if self._model_obj is None:
            if not self._weights_lazy:
                raise RuntimeError("UnitsExtractor built as a parameter carrier "
                                   "(skip_model); it has no weights by design")
            self._model_obj = self._load_model()
        return self._model_obj

    @model.setter
    def model(self, m):  # tolerate legacy `ex.model = ...` writes
        self._model_obj = m
        self._weights_lazy = True

    def _load_model(self):
        import copy
        from torch.nn.modules.utils import consume_prefix_in_state_dict_if_present
        key = (self.enc_kind, str(self.ckpt))
        cached = _HUBERT_CACHE.get(key)
        if cached is not None:
            # deepcopy: the cache holds the fp32 master copy — converting in place
            # would alias every other extractor sharing the cache (dtype mixing bug)
            return copy.deepcopy(cached).to(device=self.device, dtype=self.dtype)
        if self.enc_kind == "hubertsoft":
            m = HubertSoft()
            ckpt = torch.load(self.ckpt, map_location="cpu")
            consume_prefix_in_state_dict_if_present(ckpt, "module.")
            m.load_state_dict(ckpt)
            m.eval()
        else:
            from .cvec.contentvec import contentvec_from_hf_ckpt
            m, miss, unexp = contentvec_from_hf_ckpt(self.ckpt)
            if miss or unexp:
                raise RuntimeError(f"ContentVec ckpt key mismatch: missing={miss[:5]} unexpected={unexp[:5]}")
        # the cache entry stays a pristine fp32 CPU master; every consumer gets
        # its own converted deepcopy (no dtype aliasing across extractors)
        _HUBERT_CACHE[key] = copy.deepcopy(m)
        return m.to(device=self.device, dtype=self.dtype)

    def _ov_runner(self):
        """OpenVINO compiled contentvec (masked-graph fp32) callable, or None.

        Measured: torch t2 4489ms -> OV t2 3751ms (1.2x) at B8/T80k; parity vs the torch
        masked reference maxdiff 2.6e-4 (fp32 kernel reassociation only). Cached per
        process (preprocess workers are process-isolated). Any failure -> None -> torch,
        so the legacy path stays the correctness contract.
        """
        import os
        if os.environ.get("USVC_CPU_NO_OV"):
            return None
        cached = getattr(self, "_ov_cm", None)
        if cached is not None:
            return cached if callable(cached) else None
        if self.enc_kind not in ("contentvec", "contentvec_tta2x") or str(self.device) != "cpu":
            self._ov_cm = False
            return None
        try:
            from pathlib import Path

            from ._ov_runtime import compile_cached
            art = (Path(__file__).resolve().parents[2] / "pretrained" / "onnx_cpu"
                   / "contentvec_masked.onnx")
            if not art.exists():
                self._ov_cm = False
                return None
            # thread budget must mirror the caller's (1 in a 6-proc preprocess fan-out);
            # more here would oversubscribe the physical cores
            nt = int(os.environ.get("USVC_CPU_THREADS", "") or torch.get_num_threads())
            cm_req = compile_cached(str(art), nt)
            self._ov_cm = lambda wav_np, len_np: _ov_infer_first(cm_req, [wav_np, len_np])
        except Exception:
            self._ov_cm = False
        return self._ov_cm or None

    @torch.no_grad()
    def extract_batch(self, wavs):
        """Batched extraction: list of 1d 16k wavs -> list of [T_out, dim].

        ContentVec supports key-masked attention over padded frames natively
        (``audio_lengths`` in encode), so batching is near-exact for the valid
        region; per-clip clamp mirrors the single-clip ``extract`` gather contract
        (valid native frame count = len//320 - 1, the same formula the mask uses).
        HubertSoft has no mask path — falls back to per-clip extraction.
        """
        if self.enc_kind == "hubertsoft":
            return [self.extract(w) for w in wavs]
        from .batching import pad_batch
        wavs_t = [w.float() if torch.is_tensor(w) else torch.from_numpy(w).float() for w in wavs]
        lens = torch.tensor([w.shape[-1] for w in wavs_t])
        padded, _ = pad_batch(wavs_t)
        padded = padded.unsqueeze(1).to(device=self.device, dtype=self.dtype)
        audio_lengths = lens.to(self.device)
        layer = self.layer if self.layer else None
        _ov = self._ov_runner()
        if callable(_ov) and not self.tta_2x and layer in (None, 12):
            hidden = torch.from_numpy(_ov(padded.numpy(),
                                         audio_lengths.numpy().astype("int64")))
            units = self.model.final_proj(hidden) if self.use_proj else hidden
            results = []
            ratio = (self.hop / self.sr) / (self.hop_native / self.sr_in)
            for i in range(padded.shape[0]):
                L = int(lens[i])
                u = units[i]
                n_valid = max(1, L // 320 - 1)
                if self.align_mode == "gather":
                    T_target = frame_len_for(int(round(L * self.sr / self.sr_in)), self.hop)
                    idx = torch.clamp(torch.floor(ratio * torch.arange(T_target, device=u.device)).long(),
                                      max=n_valid - 1)
                    u = u[idx]
                results.append(u.float())
            return results
        if self.tta_2x:
            shifted = torch.roll(padded, shifts=-160, dims=-1)
            shifted[:, :, -160:] = 0
            both = torch.cat([padded, shifted], dim=0)
            hb = self.model.encode(both, layer=layer, audio_lengths=audio_lengths.repeat(2))
            B = padded.shape[0]
            hidden, hidden2 = hb[:B], hb[B:]
        else:
            hidden = self.model.encode(padded, layer=layer, audio_lengths=audio_lengths)
            hidden2 = None
        units = self.model.final_proj(hidden) if self.use_proj else hidden
        if self.tta_2x and self.use_proj:
            hidden2 = self.model.final_proj(hidden2)
        results = []
        ratio = (self.hop / self.sr) / (self.hop_native / self.sr_in)
        for i in range(padded.shape[0]):
            L = int(lens[i])
            u = units[i]  # [n, d]
            n_valid = max(1, L // 320 - 1)  # same formula as the encode() attention mask
            if self.tta_2x:
                n_, d_ = u.shape
                u = torch.stack([u, hidden2[i]], dim=1).view(n_ * 2, d_)
                n_valid *= 2  # interleaved orig/shifted pairs
            if self.align_mode == "gather":
                T_target = frame_len_for(int(round(L * self.sr / self.sr_in)), self.hop)
                idx = torch.clamp(torch.floor(ratio * torch.arange(T_target, device=u.device)).long(),
                                  max=min(u.shape[0], n_valid) - 1)
                u = u[idx]
            results.append(u.float())
        return results

    @torch.no_grad()
    def extract(self, wav16k):  # 1d 16k wav -> [T_out, dim]; gather pre-aligns to hop frames
        wav16k = wav16k.to(device=self.device, dtype=self.dtype)
        wav16k_len = wav16k.shape[-1]
        if wav16k.dim() == 1:
            wav16k = wav16k.unsqueeze(0)
        if wav16k.dim() == 2:
            wav16k = wav16k.unsqueeze(1)  # conv0 expects channel dim
        if self.enc_kind == "hubertsoft":
            units = self.model.units(wav16k)
        else:
            if self.tta_2x:  # RIFT-style TTA: original + 160-sample-shifted clip in one batched call
                shifted = torch.roll(wav16k, shifts=-160, dims=-1)
                shifted[:, -160:] = 0
                hidden_both = self.model.encode(torch.cat([wav16k, shifted], dim=0), layer=self.layer if self.layer else None)
                hidden, hidden2 = hidden_both[0:1], hidden_both[1:2]
            else:
                hidden = self.model.encode(wav16k, layer=self.layer if self.layer else None)
            units = self.model.final_proj(hidden) if self.use_proj else hidden  # RVC 3_feature256 if proj
            if self.tta_2x:
                n, d = units.shape[1], units.shape[2]
                if self.use_proj:
                    hidden2 = self.model.final_proj(hidden2)
                units = torch.stack([units, hidden2], dim=2).view(1, n * 2, d)
        units = units.squeeze(0)
        if self.align_mode == "gather":
            # dataset-hop frame index -> native encoder frame (floor, so-vits semantic);
            # T_target derives from dataset-sr length, not the 16k input length
            ratio = (self.hop / self.sr) / (self.hop_native / self.sr_in)
            T_target = frame_len_for(int(round(wav16k_len * self.sr / self.sr_in)), self.hop)
            idx = torch.clamp(torch.floor(ratio * torch.arange(T_target, device=units.device)).long(), max=units.shape[0] - 1)
            units = units[idx]
        return units.float()

def _align_to_hop(ex, L, u):
    """Gather a native hidden [n, d] onto the config's dataset-hop frame grid."""
    if ex.align_mode != "gather":
        return u.float()
    ratio = (ex.hop / ex.sr) / (ex.hop_native / ex.sr_in)
    T_target = frame_len_for(int(round(L * ex.sr / ex.sr_in)), ex.hop)
    n_valid = max(1, L // 320 - 1)
    if getattr(ex, "tta_2x", False):
        n_valid *= 2
    idx = torch.clamp(torch.floor(ratio * torch.arange(T_target, device=u.device)).long(),
                      max=n_valid - 1)
    return u[idx].float()


def extract_units_group(plain_ex, tta_ex, wavs):
    """One contentvec pass serving BOTH the plain and the tta2x units config.

    ``contentvec_tta2x`` builds ``encode(cat([wav, wav_shifted]))`` then interleaves
    ``[units_orig, units_shifted]``; its "orig" half is exactly the plain ``contentvec``
    hidden state. Running the two configs separately costs 3 forward passes per clip
    (1 plain + 2 tta); running them jointly costs 2 (orig + shifted) => -33% units time.

    Numeric contract: identical masked-attention operator, padding, dtype; the only
    difference is GEMM tiling (max |Δ| 2.2e-4 on identical clips batched together,
    cosine 1.000000 vs the per-config torch reference).

    Returns (plain_list, tta_list); the missing one is None.
    """
    from .batching import pad_batch

    need_tta = tta_ex is not None
    ex = plain_ex if plain_ex is not None else tta_ex
    wavs_t = [w.float() if torch.is_tensor(w) else torch.from_numpy(w).float() for w in wavs]
    lens = torch.tensor([w.shape[-1] for w in wavs_t])
    padded, _ = pad_batch(wavs_t)                       # [B, Tmax]
    if need_tta:
        shifted = torch.roll(padded, shifts=-160, dims=-1)
        shifted[:, -160:] = 0
        both = torch.cat([padded, shifted], dim=0)      # [2B, Tmax]
        nstream = 2
    else:
        both, nstream = padded, 1
    x = both.unsqueeze(1).to(device=ex.device, dtype=ex.dtype)
    audio_lengths = lens.repeat(nstream).to(ex.device)
    layer = ex.layer if ex.layer else None
    with torch.no_grad():
        # OpenVINO fast path: the exported graph embeds the SAME masked attention, so
        # orig/shifted are just rows of one batched call — parity contract identical to
        # the single-config OV path (max|Δ| ~2e-4 fp32, cosine 1.000000).
        _ov = ex._ov_runner() if hasattr(ex, "_ov_runner") else None
        if callable(_ov) and layer in (None, 12):
            hidden = torch.from_numpy(_ov(x.numpy(), audio_lengths.numpy().astype("int64")))
        else:
            hidden = ex.model.encode(x, layer=layer, audio_lengths=audio_lengths)
        if ex.use_proj:
            hidden = ex.model.final_proj(hidden)

    B = padded.shape[0]
    plain = [] if plain_ex is not None else None
    tta = [] if need_tta else None
    with torch.no_grad():
        for i in range(B):
            L = int(lens[i])
            orig = hidden[i]
            if plain is not None:
                plain.append(_align_to_hop(plain_ex, L, orig))
            if need_tta:
                sh = hidden[B + i]
                n_, d_ = orig.shape
                inter = torch.stack([orig, sh], dim=1).view(n_ * 2, d_)
                tta.append(_align_to_hop(tta_ex, L, inter))
    return plain, tta

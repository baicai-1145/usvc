"""Units (content encoder) extractor (DSP-001 §4.4): HubertSoft (256-d) or
ContentVec (768-d) via pure-torch Hubert; gather-aligned to dataset hop frames
(floor mapping = so-vits repeat_expand_2d_left)."""
from __future__ import annotations

import torch

from ..io.audio import frame_len_for
from ..data.feature_config import FeatureConfig
from .cvec.hubert_torch import HubertSoft

_HUBERT_CACHE = {}


class UnitsExtractor:
    _DTYPE_MAP = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}

    def __init__(self, fc, sr, hop, device="cpu", *, dtype="fp32"):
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
        self.model = self._load_model()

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
"""Unified batch schema (SVCBatch), collate, and dataset base for all backends."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


@dataclass
class SVCBatch:
    """Frame-level fields ([B,T,...]) right-padded to the batch max frame count; frame_len[b] = true (pre-pad) length."""
    units: torch.Tensor
    f0: torch.Tensor
    mel: torch.Tensor | None = None
    wav: torch.Tensor | None = None
    rms: torch.Tensor | None = None
    spk_id: torch.Tensor | None = None
    uv: torch.Tensor | None = None
    aug_shift: torch.Tensor | None = None
    pitch_token: torch.Tensor | None = None  # RVC: quantized f0 token [B, T]
    frame_len: torch.Tensor | None = None
    frame_start: torch.Tensor | None = None  # [B] crop start frame per item (0 when uncropped)
    wav_len: torch.Tensor | None = None      # [B] valid wav samples per item (rest of wav is zero-pad)
    key: list[str] = field(default_factory=list)

    def pin_memory(self):
        # gpu-v3: DataLoader's pin_memory_device recursion never reaches inside a custom
        # dataclass — it checks hasattr(data, 'pin_memory') BEFORE mappings/sequences, and
        # a dataclass without this method silently ships every tensor UNPINNED. Pageable
        # HtoD copies are synchronous even with non_blocking=True: measured 5-7 ms/step
        # of 'Memcpy HtoD (Pageable)' inside the sovits graph step. Pinning here makes the
        # grapher's input copies genuinely async.
        import dataclasses
        updates = {}
        for f in dataclasses.fields(self):
            v = getattr(self, f.name)
            if torch.is_tensor(v) and v.device.type == "cpu" and not v.is_pinned():
                updates[f.name] = v.pin_memory()
        return dataclasses.replace(self, **updates) if updates else self


def _pad_stack(tensors, dim=0):
    """list of [T,...] -> [B, Tmax, ...] right-padded with 0 along dim 0.

    Single-allocation + copy_ implementation: the naive F.pad+torch.stack path
    materializes each padded item AND the final batch (2x peak memory traffic,
    measured ~128ms/batch for wav-domain collations). copy_ into a zeroed
    destination is one pass and ~2-4x faster in practice."""
    max_len = max(t.shape[0] for t in tensors)
    shape = (len(tensors), max_len) + tuple(tensors[0].shape[1:])
    out = torch.zeros(shape, dtype=tensors[0].dtype)
    for i, t in enumerate(tensors):
        out[i, :t.shape[0]].copy_(t)
    return out


def svc_collate(samples):
    """dicts -> SVCBatch; presence of optional fields is keyed off samples[0] (mixed-key batches drop them)."""
    keys = [s.get("key", str(i)) for i, s in enumerate(samples)]
    frame_len = torch.tensor([s["units"].shape[0] for s in samples], dtype=torch.long)
    batch = SVCBatch(units=_pad_stack([s["units"] for s in samples]),
                     f0=_pad_stack([s["f0"].unsqueeze(-1) for s in samples]).squeeze(-1),
                     frame_len=frame_len, key=keys)
    s0 = samples[0]
    if "mel" in s0 and s0["mel"] is not None: batch.mel = _pad_stack([s["mel"] for s in samples])
    if "wav" in s0 and s0["wav"] is not None:
        wavs = [s["wav"] for s in samples]
        max_w = max(w.shape[0] for w in wavs)
        wav_out = torch.zeros(len(wavs), max_w, dtype=wavs[0].dtype)
        for i, w in enumerate(wavs):
            wav_out[i, :w.shape[0]].copy_(w)
        batch.wav = wav_out
        batch.wav_len = torch.tensor([w.shape[0] for w in wavs], dtype=torch.long)
    if "frame_start" in s0 and s0["frame_start"] is not None:
        batch.frame_start = torch.tensor([int(s.get("frame_start", 0)) for s in samples], dtype=torch.long)
    elif batch.frame_len is not None:
        batch.frame_start = torch.zeros_like(batch.frame_len)
    if "rms" in s0 and s0["rms"] is not None: batch.rms = _pad_stack([s["rms"].unsqueeze(-1) for s in samples]).squeeze(-1)
    if "spk_id" in s0 and s0["spk_id"] is not None: batch.spk_id = torch.tensor([s["spk_id"] for s in samples], dtype=torch.long)
    if "uv" in s0 and s0["uv"] is not None: batch.uv = _pad_stack([s["uv"].unsqueeze(-1) for s in samples]).squeeze(-1)
    if "aug_shift" in s0 and s0["aug_shift"] is not None:
        aug = [s["aug_shift"] for s in samples]
        batch.aug_shift = torch.tensor(aug, dtype=torch.float32) if aug[0].ndim == 0 else _pad_stack(aug)
    if "pitch_token" in s0 and s0["pitch_token"] is not None:
        batch.pitch_token = _pad_stack([s["pitch_token"].unsqueeze(-1) for s in samples]).squeeze(-1).long()
    return batch


class BaseSVCDataset(Dataset):
    # Subclass: populate self.keys in __init__, implement _load_one(key)->dict (>= {units, f0})
    def __init__(self, dataset_dir, split="train", max_frames=256, augment=True, seed=42):
        self.dataset_dir = dataset_dir
        self.split, self.max_frames, self.augment = split, max_frames, augment
        self.keys = []
        self._rng = torch.Generator().manual_seed(seed)
        self._aug_mel_dir: Path | None = None  # pitch-aug feature dirs (None = no augmentation)
        self._aug_shift_dir: Path | None = None

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, idx):
        item = self._load_one(self.keys[idx])
        item["key"] = self.keys[idx]
        item = self._crop(item)
        return self._augment(item) if self.augment and self.split == "train" else item

    def _load_one(self, key):
        raise NotImplementedError

    def _augment(self, item):
        return item

    def _pitch_augment(self, item):
        # DDSP-SVC style: 50% swap in precomputed aug_mel + f0 shift by the file's aug_shift.
        # aug_shift is ALWAYS attached ([1,1], 0 = no shift) so svc_collate never sees a missing key
        # in a mixed batch (it keys off samples[0]) — shape [1,1] matches DDSP convention [[shift]]
        # so aug_shift_embed(aug_shift/5) broadcast to x is [B,1,dim].
        if not self.augment or self._aug_mel_dir is None or self._aug_shift_dir is None:
            return item
        if item.get("mel") is None:
            # Phase-1 online layout: pitch augmentation substitutes precomputed
            # aug_mel, which is a stored-feature artifact. With mel computed
            # online there is nothing to substitute — augmentation degrades to
            # no-op (use_pitch_aug configs should preprocess with USVC_STORE_SMS=1).
            item["aug_shift"] = torch.zeros(1, 1)
            return item
        if torch.rand(1, generator=self._rng).item() >= 0.5:
            item["aug_shift"] = torch.zeros(1, 1); return item  # 50% un-augmented
        spk, fn = item["key"]
        stem = fn.rsplit(".", 1)[0] + ".pt"
        aug_mel_path, aug_shift_path = self._aug_mel_dir / spk / stem, self._aug_shift_dir / spk / stem
        from ..io.pack_read import packed_available as _pa
        if not _pa(self.dataset_dir) and (not aug_mel_path.is_file() or not aug_shift_path.is_file()):
            item["aug_shift"] = torch.zeros(1, 1); return item
        from ..io.pack_read import packed_available, get_reader
        if packed_available(self.dataset_dir):
            r = get_reader(self.dataset_dir)
            h_aug = self.feature_hashes.get("aug_shift", "")
            h_mel = self.feature_hashes.get("aug_mel", "")
            if r.exists(f"aug_shift/{h_aug}", spk, fn.rsplit(".", 1)[0]) and r.exists(f"aug_mel/{h_mel}", spk, fn.rsplit(".", 1)[0]):
                shift = r.read(f"aug_shift/{h_aug}", spk, fn.rsplit(".", 1)[0]).item()
                item["mel"] = r.read(f"aug_mel/{h_mel}", spk, fn.rsplit(".", 1)[0])[:item["mel"].shape[0]]
                item["f0"] = item["f0"] * (2.0 ** (shift / 12.0))
                item["aug_shift"] = torch.tensor([[shift]], dtype=torch.float32)
                return item
            item["aug_shift"] = torch.zeros(1, 1); return item
        shift = self._load_pt(aug_shift_path).item()
        item["mel"] = self._load_pt(aug_mel_path)[:item["mel"].shape[0]]
        item["f0"] = item["f0"] * (2.0 ** (shift / 12.0))
        item["aug_shift"] = torch.tensor([[shift]], dtype=torch.float32)
        return item

    def _crop(self, item):
        # random temporal crop to max_frames (train: random start; val/test: 0); shorter samples pass through
        T = item["units"].shape[0]
        if T <= self.max_frames:
            item.setdefault("frame_start", 0)
            # wav is sample-domain: for short clips no crop applies, but the wav
            # still must not exceed what the online features consume downstream.
            return item
        start = int(torch.randint(0, T - self.max_frames + 1, (1,), generator=self._rng).item()) \
            if self.split == "train" else 0
        out = {k: v[start:start + self.max_frames] if isinstance(v, torch.Tensor) and v.ndim >= 1 and v.shape[0] == T
               else v for k, v in item.items()}
        # wav is sample-domain and therefore ESCAPED the frame-length crop above
        # (shape[0] != T): every batch was collating/transferring the FULL clip
        # waveform (measured: 297k samples vs the 88k the segment needs = 3.4x
        # wasted decode/copy/H2D bandwidth). Crop it to the segment's sample span
        # plus one hop of slack (online features use len//hop+1 frames).
        wav = out.get("wav")
        if isinstance(wav, torch.Tensor) and wav.ndim == 1:
            # wav is sample-domain and therefore ESCAPED the frame crop above:
            # every batch was collating/transferring the FULL clip waveform
            # (measured: 297k samples vs the 88k the segment needs = 3.4x wasted
            # copy/H2D/fill bandwidth on long clips). Crop it WITH the STFT
            # context margins the online mel/spec computation needs, aligned to
            # whole hops, so interior frames stay bit-identical to the
            # full-wav-computed-then-sliced pipeline: hop-aligned cropping shifts
            # the frame grid exactly, and >= (win-hop)/2 context on both sides
            # makes every interior frame's window content identical.
            hop = getattr(self, "_hop", 512)
            ctx = 4 * hop  # >= (win_length - hop)/2 for win<=4608@hop512, hop-aligned
            seg_lo = start * hop
            seg_hi = seg_lo + self.max_frames * hop
            c_lo = max(0, seg_lo - ctx)
            c_hi = min(wav.shape[0], seg_hi + ctx)
            out["wav"] = wav[c_lo:c_hi]
            # frame_start tells the online slicer where frame `start` of the full
            # grid sits INSIDE the cropped wav: frame f of the full clip begins at
            # sample f*hop; inside the crop it begins at f*hop - c_lo samples, i.e.
            # frame (f*hop - c_lo)//hop = f - c_lo//hop. Since slicing wants frames
            # [start, start+T) of the full grid, the crop-relative index is
            # start - c_lo//hop.
            out["frame_start"] = start - c_lo // hop
            return out
        out["frame_start"] = start
        return out
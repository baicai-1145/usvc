"""HDD-friendly MLX Pack DataLoader: sequential offset-bucketed reads + parallel decode + batched mel + async prefetch."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import queue
import random
import sqlite3
import threading
from pathlib import Path
from typing import Iterator

import mlx.core as mx
import numpy as np

from usvc.io.pack import PackReader

__all__ = ["MlxPackDataLoader"]


class MlxPackDataLoader:
    """Streams batches from a single pack.bin on HDD with minimal seek overhead and parallel CPU decode."""

    def __init__(
        self,
        dataset_dir: str | Path,
        batch_size: int = 16,
        max_frames: int = 128,
        sr: int = 44100,
        hop: int = 512,
        n_mels: int = 128,
        bucket_size: int = 64,
        prefetch: int = 4,
        num_workers: int = 4,
        seed: int = 42,
        return_audio: bool = False,
    ):
        self.dataset_dir = Path(dataset_dir)
        self.batch_size = int(batch_size)
        self.max_frames = int(max_frames)
        self.sr = int(sr)
        self.hop = int(hop)
        self.n_mels = int(n_mels)
        self.bucket_size = int(bucket_size)
        self.prefetch = int(prefetch)
        self.num_workers = max(1, int(num_workers))
        self.seed = int(seed)
        self.return_audio = bool(return_audio)

        self._tls = threading.local()
        conn = sqlite3.connect(str(self.dataset_dir / "pack.idx"))
        feats = [r[0] for r in conn.execute("SELECT DISTINCT feature FROM blocks").fetchall()]
        self.audio_tag = next((f for f in feats if f.startswith("audio44k")), "audio44k/flac")
        self.units_tag = next((f for f in feats if f.startswith("units/")), None)
        self.f0_tag = next((f for f in feats if f.startswith("f0/")), None)
        if not self.units_tag or not self.f0_tag:
            conn.close()
            raise ValueError(f"Pack missing units/f0 tags: {feats}")
        self._ordered_items = conn.execute(
            "SELECT speaker, stem FROM blocks WHERE feature = ? ORDER BY offset",
            (self.audio_tag,),
        ).fetchall()
        conn.close()
        self._epoch = 0

        # Precompute STFT Hann window & mel filterbank once on CPU (zero per-sample overhead, zero Metal contention)
        import librosa
        self._n_fft = 2048
        self._win_length = 2048
        n = np.arange(self._win_length, dtype=np.float32)
        self._hann = (0.5 - 0.5 * np.cos(2.0 * np.pi * n / self._win_length)).astype(np.float32)
        self._mel_basis_t = librosa.filters.mel(
            sr=self.sr, n_fft=self._n_fft, n_mels=self.n_mels, fmin=40.0, fmax=16000.0,
        ).astype(np.float32).T  # [n_fft//2+1, n_mels]

    def _make_epoch_order(self) -> list[tuple[str, str]]:
        rng = random.Random(self.seed + self._epoch)
        self._epoch += 1
        buckets = [
            self._ordered_items[i : i + self.bucket_size]
            for i in range(0, len(self._ordered_items), self.bucket_size)
        ]
        rng.shuffle(buckets)
        out: list[tuple[str, str]] = []
        for b in buckets:
            b_copy = list(b)
            rng.shuffle(b_copy)
            out.extend(b_copy)
        return out

    def _get_reader(self) -> PackReader:
        r = getattr(self._tls, "reader", None)
        if r is None:
            r = PackReader(self.dataset_dir)
            self._tls.reader = r
        return r

    def _decode_one(self, item: tuple[str, str], seed_i: int):
        spk, stem = item
        fstem = stem[:-4] if stem.endswith(".wav") else stem
        reader = self._get_reader()
        try:
            u_t = reader.read(self.units_tag, spk, fstem)
            f_t = reader.read(self.f0_tag, spk, fstem)
            a_t = reader.read(self.audio_tag, spk, stem)
        except KeyError:
            return None
        if u_t is None or f_t is None or a_t is None:
            return None
        T = self.max_frames
        u = u_t.numpy().astype(np.float32)
        f0 = f_t.numpy().astype(np.float32).reshape(-1)
        wav = a_t.numpy().astype(np.float32).reshape(-1)
        t_clip = min(u.shape[0], f0.shape[0], max(1, (len(wav) - self.hop) // self.hop + 1))
        if t_clip > T:
            s = random.Random(seed_i).randint(0, t_clip - T)
            u_s = u[s : s + T]
            f_s = f0[s : s + T]
            w_start = s * self.hop
            w_end = min(len(wav), (s + T) * self.hop + 2048)
            w_s = wav[w_start:w_end]
        else:
            u_s = u[:t_clip]
            f_s = f0[:t_clip]
            w_s = wav
        # Pad wav segment to fixed length for batched mel
        w_len = T * self.hop + 2048
        w_pad = np.zeros(w_len, dtype=np.float32)
        n_copy = min(len(w_s), w_len)
        w_pad[:n_copy] = w_s[:n_copy]
        # Compute log-mel on CPU inside worker thread using pure NumPy (releases GIL, zero Metal queue contention)
        pad_l = (self._win_length - self.hop) // 2
        pad_r = (self._win_length - self.hop + 1) // 2
        padded = np.pad(w_pad, (pad_l, pad_r), mode="reflect")
        frames = np.lib.stride_tricks.sliding_window_view(padded, self._win_length)[:: self.hop][:T]
        spec = np.abs(np.fft.rfft(frames * self._hann, n=self._n_fft, axis=-1)).astype(np.float32)
        mel = np.log(np.maximum(spec @ self._mel_basis_t, 1e-5))  # [<=T, n_mels]
        nm = min(T, mel.shape[0])
        # Vectorized frame RMS
        n = min(T, u_s.shape[0], f_s.shape[0], nm)
        vol = np.zeros(T, dtype=np.float32)
        w_trim = w_pad[: n * self.hop]
        if len(w_trim) >= self.hop:
            frames = w_trim.reshape(-1, self.hop)
            vol[: len(frames)] = np.sqrt(np.mean(frames * frames, axis=1) + 1e-8)
        if self.return_audio:
            return u_s[:n], f_s[:n], mel[:n], vol, n, spec[:n], w_pad[: T * self.hop]
        return u_s[:n], f_s[:n], mel[:n], vol, n

    def _load_batch(self, items: list[tuple[str, str]], rng: random.Random, pool: ThreadPoolExecutor) -> dict[str, mx.array]:
        B, T = len(items), self.max_frames
        seeds = [rng.randint(0, 2**31 - 1) for _ in items]
        decoded = list(pool.map(self._decode_one, items, seeds))

        units_b = np.zeros((B, T, 768), dtype=np.float32)
        f0_b = np.zeros((B, T), dtype=np.float32)
        mel_b = np.zeros((B, T, self.n_mels), dtype=np.float32)
        vol_b = np.zeros((B, T), dtype=np.float32)
        spk_b = np.zeros((B,), dtype=np.int32)
        if self.return_audio:
            spec_b = np.zeros((B, T, self._n_fft // 2 + 1), dtype=np.float32)
            wav_b = np.zeros((B, T * self.hop), dtype=np.float32)

        len_b = np.zeros((B,), dtype=np.int32)
        for i, d in enumerate(decoded):
            if d is None:
                len_b[i] = T
                continue
            if self.return_audio:
                u_s, f_s, m_s, vol, n, sp_s, w_s = d
                spec_b[i, :n] = sp_s
                wav_b[i] = w_s
            else:
                u_s, f_s, m_s, vol, n = d
            units_b[i, :n] = u_s
            f0_b[i, :n] = f_s
            mel_b[i, :n] = m_s
            vol_b[i] = vol
            len_b[i] = n

        out = {
            "units": mx.array(units_b),
            "f0": mx.array(f0_b),
            "mel": mx.array(mel_b),
            "volume": mx.array(vol_b),
            "rms": mx.array(vol_b),
            "spk_id": mx.array(spk_b),
            "frame_len": mx.array(len_b),
        }
        if self.return_audio:
            out["spec"] = mx.array(spec_b)
            out["wav"] = mx.array(wav_b)
        return out

    def __iter__(self) -> Iterator[dict[str, mx.array]]:
        order = self._make_epoch_order()
        batches = [
            order[i : i + self.batch_size]
            for i in range(0, len(order) - self.batch_size + 1, self.batch_size)
        ]
        q: queue.Queue = queue.Queue(maxsize=max(1, self.prefetch))
        stop = threading.Event()
        rng = random.Random(self.seed + self._epoch * 997)

        def _producer():
            with ThreadPoolExecutor(max_workers=self.num_workers) as pool:
                try:
                    for items in batches:
                        if stop.is_set():
                            break
                        q.put((None, self._load_batch(items, rng, pool)))
                except BaseException as exc:
                    q.put((exc, None))
                finally:
                    q.put((None, None))

        th = threading.Thread(target=_producer, daemon=True)
        th.start()
        try:
            while True:
                exc, item = q.get()
                if exc is not None:
                    raise exc
                if item is None:
                    break
                yield item
        finally:
            stop.set()
            th.join(timeout=2.0)

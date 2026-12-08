"""GAN/VITS loss primitives shared by so-vits and RVC backends."""
import torch
import torch.nn.functional as F

from ..backends.sovits.model import mel_spectrogram, spec_to_mel


def lsgan_disc_loss(real_logits, fake_logits):
    # LSGAN: D wants Dr->1, Df->0; summed over discriminators (so-vits/RVC, NOT /N)
    loss = 0.0
    for dr, df in zip(real_logits, fake_logits):
        loss = loss + F.mse_loss(dr, torch.ones_like(dr)) + F.mse_loss(df, torch.zeros_like(df))
    return loss


def lsgan_gen_loss(fake_logits):
    loss = 0.0
    for df in fake_logits:  # G wants Df->1; summed (matches so-vits/RVC)
        loss = loss + F.mse_loss(df, torch.ones_like(df))
    return loss


def feature_match_loss(real_fmaps, fake_fmaps, weight=2.0):
    # L1 between intermediate D features, sum over discriminators x layers (so-vits/RVC use weight 2.0)
    loss = 0.0
    for real_layers, fake_layers in zip(real_fmaps, fake_fmaps):
        for r, f in zip(real_layers, fake_layers):
            loss = loss + F.l1_loss(f, r.detach())
    return weight * loss


def kl_loss(z_p, logs_q, m_p, logs_p, z_mask=None):
    # so-vits simplified KL: logs_p - logs_q - 0.5 + 0.5*(z_p-m_p)²*exp(-2·logs_p)
    kl = logs_p - logs_q - 0.5 + 0.5 * (z_p - m_p) ** 2 * torch.exp(-2 * logs_p)
    if z_mask is not None:
        # normalize by ACTIVE FRAMES (z_mask.sum()), not elements — [B,1,T] mask broadcasts over C in the
        # numerator, so this is per-frame channel-summed KL (~1/C vs a per-element mean, breaks c_kl balance)
        return (kl * z_mask).sum() / (z_mask.sum() + 1e-8)
    return kl.mean()


def slice_wave_real(wave, ids_slice, segment, hop):
    # [B,L]|[B,1,L] -> [B,1,segment] at ids_slice*hop (vectorized, CUDA-graph safe)
    if wave.dim() == 2:
        wave = wave.unsqueeze(1)
    idx = (ids_slice * hop).unsqueeze(1) + torch.arange(segment, device=wave.device)
    return wave[:, 0, :].gather(1, idx).unsqueeze(1)


def slice_mel(mel_full, ids_slice, seg_frames):
    # [B, n_mels, T] -> [B, n_mels, seg] at the same speech segment
    idx = ids_slice.unsqueeze(1) + torch.arange(seg_frames, device=mel_full.device)
    return mel_full.gather(2, idx.unsqueeze(1).expand(mel_full.shape[0], mel_full.shape[1], seg_frames))


def gan_g_loss(discriminator, out, batch, mel_args, c_mel, c_kl, hop, use_lf0=False, mel_clip_val=None, mel_eps=None,
               defer_items=False, real_fmaps=None):
    # VITS generator loss: lsgan + feature-match + mel-L1 + kl (+ optional lf0).
    # mel_clip_val/eps default to so-vits values; RVC passes 2e-6/2e-7 explicitly.
    # defer_items=True: sub dict keeps tensors instead of .item() floats — required inside
    # CUDA graph capture (host syncs are illegal); callers read .item() after replay.
    wave_gen = out["wave_gen"]; segment = wave_gen.shape[-1]
    if real_fmaps is None:
        # legacy standalone path: full D(y, y_hat) forward inside the G step
        wave_real_sliced = slice_wave_real(batch.wav, out["ids_slice"], segment, hop)
        real_logits, fake_logits, real_fmaps, fake_fmaps = discriminator(wave_real_sliced.detach(), wave_gen)
    else:
        # gpu-v3: reuse the D step's real fmaps — bitwise exact because fm-loss reads them
        # detached (no autograd), and saves one entire D(y) forward per step. The G step
        # still needs its own D(y_hat) forward WITH grad into wave_gen.
        fake_logits, fake_fmaps = [], []
        for d in discriminator.discriminators:
            lg, fm = d(wave_gen)
            fake_logits.append(lg); fake_fmaps.append(fm)
    loss_gen = lsgan_gen_loss(fake_logits)
    loss_fm = feature_match_loss(real_fmaps, fake_fmaps, weight=2.0)
    loss_kl = kl_loss(out["z_p"], out["logs_q"], out["m_p"], out["logs_p"], out["z_mask"])

    n_fft, n_mels, sr, _, win, fmin, fmax = mel_args
    spec_kw = {} if mel_clip_val is None else {"clip_val": mel_clip_val}
    mel_kw = spec_kw.copy()
    if mel_eps is not None: mel_kw["eps"] = mel_eps
    y_mel = slice_mel(spec_to_mel(batch.mel, n_fft, n_mels, sr, fmin, fmax, **spec_kw), out["ids_slice"], segment // hop)
    y_hat_mel = mel_spectrogram(wave_gen.squeeze(1), n_fft, n_mels, sr, hop, win, fmin, fmax, **mel_kw)
    loss_mel = F.l1_loss(y_mel, y_hat_mel)

    it = (lambda v: v.detach()) if defer_items else (lambda v: v.item())
    sub = {"g/gan": it(loss_gen), "g/fm": it(loss_fm), "g/mel": it(loss_mel), "g/kl": it(loss_kl)}
    if use_lf0 and isinstance(out.get("pred_lf0"), torch.Tensor):
        loss_lf0 = F.mse_loss(out["pred_lf0"], out["lf0"]); sub["g/lf0"] = it(loss_lf0)
    else:
        # torch.zeros(()) not torch.tensor(0.0): the latter is a host->device copy
        # of an unpinned CPU scalar, illegal inside CUDA graph capture (rvc use_lf0=False path)
        loss_lf0 = torch.zeros((), device=wave_gen.device)
        if use_lf0: sub["g/lf0"] = it(loss_lf0)
    return loss_gen + loss_fm + c_mel * loss_mel + c_kl * loss_kl + loss_lf0, sub


def _mpd_merged(discriminator, y, y_hat):
    # gpu-v3 R2: run the (real, fake) pair as ONE batch of 2B through each discriminator.
    # Conv math is batch-independent, so logits/fmaps match the two separate passes;
    # kernel count per D fwd+bwd halves and the occupancy tail of every small conv is
    # amortized over 2x the work. Same numerics class as batched_disc (cuDNN may pick
    # different kernels at 2B; loss trajectory is gated, not bitwise).
    B = y.shape[0]
    cat = torch.cat([y, y_hat], dim=0)
    rs, gs, fr = [], [], []
    for d in discriminator.discriminators:
        o, fmap = d(cat)
        rs.append(o[:B]); gs.append(o[B:])
        fr.append([f[:B] for f in fmap])
    return rs, gs, fr


def gan_d_loss(discriminator, out, batch, hop, defer_items=False, merged=False):
    wave_gen = out["wave_gen"].detach(); segment = wave_gen.shape[-1]
    wave_real_sliced = slice_wave_real(batch.wav, out["ids_slice"], segment, hop)
    if merged:
        real_logits, fake_logits, real_fmaps = _mpd_merged(discriminator, wave_real_sliced, wave_gen)
    else:
        real_logits, fake_logits, real_fmaps, _ = discriminator(wave_real_sliced, wave_gen)
    loss_d = lsgan_disc_loss(real_logits, fake_logits)
    return loss_d, {"d/gan": loss_d.detach() if defer_items else loss_d.item()}, real_fmaps


def attach_real_fmaps(out, real_fmaps):
    # gpu-v3: stash the D step's real fmaps on the shared per-batch `out` dict so the G
    # step can reuse them instead of re-running an entire D(y) forward. The dict is
    # freshly built by forward_generator every step, so nothing leaks across batches.
    out["_real_fmaps"] = real_fmaps
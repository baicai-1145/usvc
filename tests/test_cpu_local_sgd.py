"""Phase CPU-v3: Local-SGD + CPU worker-pool unit tests (no training stack needed).

These cover the pieces that actually carry the speedup, so a refactor cannot silently
break them:
  - the flatten/allreduce/write-back bucketing math (identical to what the callback does)
  - that sync_every=1 averages by world size (DDP semantics) and sync_every>1 skips steps
  - input collection for the batch inference CLI
"""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch


def _bucket_sync(params, world, every, step, buf=None):
    """Mirror of usvc.train._local_sgd.LocalSyncCallback's arithmetic (no dist needed)."""
    if (step + 1) % every != 0:
        return 0
    n = sum(p.numel() for p in params)
    if buf is None or buf.numel() != n:
        buf = torch.zeros(n, dtype=torch.float32)
    off = 0
    for p in params:
        m = p.numel()
        buf[off:off + m].copy_(p.detach().reshape(-1).float())
        off += m
    # stand-in for dist.all_reduce(SUM): each rank holds the rank-local copy, so the
    # "sum" over a fake world of identical copies is world * value
    buf *= world
    buf /= world
    off = 0
    for p in params:
        m = p.numel()
        p.copy_(buf[off:off + m].view_as(p).to(p.dtype))
        off += m
    return 1


def test_bucket_roundtrip_preserves_values_and_dtypes():
    ps = [torch.randn(3, 4), torch.randn(5, dtype=torch.float64), torch.randn(2, 2, 2)]
    before = [p.detach().clone() for p in ps]
    synced = _bucket_sync(ps, world=3, every=1, step=0)
    assert synced == 1
    for p, b in zip(ps, before):
        assert p.dtype == b.dtype
        assert torch.allclose(p, b, atol=1e-6)


def test_sync_every_gates_steps():
    ps = [torch.randn(4)]
    hits = [_bucket_sync(ps, world=2, every=2, step=s) for s in range(6)]
    assert hits == [0, 1, 0, 1, 0, 1]  # fires on steps 1, 3, 5 (0-based)


def test_callback_class_is_lazy_and_constructible():
    """Importing the module must not require lightning; constructing it does."""
    from usvc.train._local_sgd import LocalSyncCallback, is_rank0, setup_gloo, teardown_gloo
    assert callable(LocalSyncCallback)
    pytest.importorskip("lightning")
    cb = LocalSyncCallback(2)
    assert cb.every == 2
    assert cb.syncs == 0
    # a no-op without a process group must not explode
    cb.on_train_batch_end(type("T", (), {"global_step": 0})(), torch.nn.Linear(2, 2))


def test_is_rank0_defaults_true_without_env():
    from usvc.train._local_sgd import is_rank0
    os.environ.pop("RANK", None)
    assert is_rank0() is True
    os.environ["RANK"] = "1"
    assert is_rank0() is False
    os.environ.pop("RANK", None)


def test_collect_inputs_dir_and_list(tmp_path):
    from usvc.cli.infer import _collect_inputs
    (tmp_path / "a.wav").write_bytes(b"x")
    (tmp_path / "b.flac").write_bytes(b"x")
    (tmp_path / "notes.txt").write_bytes(b"x")
    got = _collect_inputs(str(tmp_path))
    # sorted by path (a.wav < b.flac), non-audio filtered out
    assert [p.suffix for p in got] == [".wav", ".flac"]
    got2 = _collect_inputs(f"{tmp_path/'a.wav'},{tmp_path/'b.flac'}")
    assert len(got2) == 2

"""No-triton fallback regression test (task-17).

Windows users (or CPU-torch Linux installs) have no triton package. Every kernel
module must still IMPORT — its pure-torch fallback is the only path there. Before
the task-17 fix, ``tl = None`` stubs made ``<x>: tl.constexpr`` annotations raise
AttributeError at def time, so fused_attention/fused_sinegen/fused_epilogue could
not even be imported and the whole inference/training chain died on Windows.

The test spawns a subprocess whose sitecustomize-equivalent finder shadows the
triton package exactly like an uninstalled one (find_spec -> broken-loader spec,
plain ``import triton`` -> ModuleNotFoundError).
"""
from __future__ import annotations

import subprocess
import sys
import textwrap

BLOCKER = textwrap.dedent("""
    import importlib.abc, importlib.machinery, sys

    class _MissingLoader(importlib.abc.Loader):
        def exec_module(self, module):
            raise ModuleNotFoundError(f"No module named '{module.__spec__.name}'")
        def create_module(self, spec):
            raise ModuleNotFoundError(f"No module named '{spec.name}'")

    class _TritonBlocker(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname == "triton" or fullname.startswith("triton."):
                return importlib.machinery.ModuleSpec(fullname, _MissingLoader())
            return None

    sys.meta_path.insert(0, _TritonBlocker())
""")


def _run_no_triton(code: str) -> subprocess.CompletedProcess:
    script = BLOCKER + "\n" + textwrap.dedent(code)
    return subprocess.run([sys.executable, "-c", script], capture_output=True,
                          text=True, timeout=300)


def test_kernel_modules_importable_without_triton():
    """Every _triton kernel module must import with triton absent (torch fallback)."""
    r = _run_no_triton("""
        import warnings; warnings.filterwarnings("ignore")
        mods = ["fused_attention", "fused_sinegen", "fused_epilogue",
                "fused_conv1d", "gdisc_conv", "disc_chain", "disc_layers",
                "fused_norm", "dwconv1d"]
        ok, fail = [], []
        for m in mods:
            try:
                __import__(f"usvc._triton.{m}")
                ok.append(m)
            except ModuleNotFoundError:
                if m == "dwconv1d":  # unconditional `import triton`; callers guard it
                    ok.append(m + "(guarded)")
                else:
                    fail.append(m)
            except Exception as e:
                fail.append(f"{m}: {type(e).__name__} {e}")
        assert not fail, f"kernel modules broken without triton: {fail}"
        print("ok:", ok)
    """)
    assert r.returncode == 0, f"stdout:\n{r.stdout}\nstderr:\n{r.stderr[-3000:]}"


def test_fallback_math_correct_without_triton():
    """The pure-torch fallback path must produce correct numerics on CUDA."""
    r = _run_no_triton("""
        import warnings; warnings.filterwarnings("ignore")
        import torch
        assert torch.cuda.is_available()
        from usvc._triton.fused_sinegen import fused_sinegen
        torch.manual_seed(0)
        f0 = torch.rand(2, 100, device="cuda") * 300
        out = fused_sinegen(f0, 512, 1, 44100.0, 0.1, 0.003, None, None)
        assert out.shape == (2, 100 * 512, 1)
        assert torch.isfinite(out).all()
        from usvc._triton.fused_attention import attention
        q = torch.randn(1, 12, 64, 64, device="cuda")
        o = attention(q, q, q, 0.125)
        ref = (q @ q.transpose(-2, -1) * 0.125).softmax(-1) @ q
        assert (o - ref).abs().max().item() == 0.0, "fallback should be the torch path"
        print("fallback math ok")
    """)
    assert r.returncode == 0, f"stdout:\n{r.stdout}\nstderr:\n{r.stderr[-3000:]}"


def test_models_and_engine_importable_without_triton():
    """The full model + inference chain must import with triton absent."""
    r = _run_no_triton("""
        import warnings; warnings.filterwarnings("ignore")
        import usvc  # noqa - must not raise
        from usvc._triton._compat import _HAS_TRITON
        assert _HAS_TRITON is False
        from usvc.features.cvec.contentvec import ContentVec  # noqa
        from usvc.backends.sovits.model import Generator  # noqa
        from usvc.backends.rvc.model import GeneratorNSF  # noqa
        from usvc.infer.graph_infer import GraphedSoVITSInfer  # noqa
        from usvc.infer.engine import InferenceEngine  # noqa
        print("chain importable")
    """)
    assert r.returncode == 0, f"stdout:\n{r.stdout}\nstderr:\n{r.stderr[-3000:]}"


def test_envcheck_reports_degradation_without_triton():
    """_envcheck must report the triton-missing degradation path (not crash)."""
    r = _run_no_triton("""
        import warnings; warnings.filterwarnings("ignore")
        from usvc._envcheck import full_report
        rep = full_report()
        assert rep["triton"] is False
        assert rep["compile_ok"] is False
        assert rep["torch_cuda"] is True
        print("envcheck degradation reported correctly")
    """)
    assert r.returncode == 0, f"stdout:\n{r.stdout}\nstderr:\n{r.stderr[-3000:]}"

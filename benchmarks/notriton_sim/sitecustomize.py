"""Simulate a no-triton environment exactly as if the package were uninstalled.

find_spec returns a spec whose loader raises ModuleNotFoundError, which is
what PathFinder itself produces for a missing package. Crucially, torch's
presence probe `importlib.util.find_spec('triton')` receives a spec object
WITHOUT raising (like a real scan that finds nothing returns None — semantically
equivalent outcome: triton ops are never registered, and plain `import triton`
fails).
"""
import importlib.abc
import importlib.machinery
import sys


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

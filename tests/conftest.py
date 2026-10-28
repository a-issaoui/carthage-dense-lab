"""Shared pytest fixtures. tests/test_engine.py used a `make_engine` fixture that was never imported into the
standalone tree, so every case there errored or skipped silently; this provides it (and the GPU hygiene it relied on)."""
import gc
import os

import pytest


def _torch():
    try:
        import torch
    except ImportError:  # the pure-Python tool tests must not need torch
        return None
    return torch


@pytest.fixture(autouse=True)
def _free_gpu_memory():
    """Release engines (and their CUDA graphs) built by one test before the next loads more: 4 GB GPU."""
    yield
    gc.collect()
    torch = _torch()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


@pytest.fixture
def make_engine():
    """Factory for the Python CarthageEngine; every engine it built drops its tensors at teardown, so VRAM is released
    even when a failing test's traceback still references the engine object."""
    from runtime.engine import CarthageEngine
    built = []

    def factory(*args, **kwargs):
        e = CarthageEngine(*args, **kwargs)
        built.append(e)
        return e

    yield factory
    for e in built:
        e.__dict__.clear()
    built.clear()
    gc.collect()
    torch = _torch()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _restored_env():
    saved = dict(os.environ)
    yield
    for k in [k for k in os.environ if k not in saved]:
        del os.environ[k]
    os.environ.update(saved)


# In-process engines write os.environ (runtime.hw.apply_omp's OpenMP settings; NativeDense's accepted CARTHAGE_* flags,
# often from a module-scoped fixture; the carthage_lib bench adapter): restore the whole environment after each test and
# after each module, so a later subprocess starts clean.
_restore_env_module = pytest.fixture(autouse=True, scope="module")(_restored_env)
_restore_env = pytest.fixture(autouse=True)(_restored_env)

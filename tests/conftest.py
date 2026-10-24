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


@pytest.fixture(autouse=True)
def _restore_openmp_env():
    """In-process engines apply OpenMP settings to os.environ (runtime.hw.apply_omp); restore them after each test so
    a later subprocess starts clean."""
    saved = {k: v for k, v in os.environ.items() if k.startswith(("OMP_", "GOMP_"))}
    yield
    for k in [k for k in os.environ if k.startswith(("OMP_", "GOMP_"))]:
        del os.environ[k]
    os.environ.update(saved)

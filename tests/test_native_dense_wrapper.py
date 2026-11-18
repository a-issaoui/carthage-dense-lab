"""CPU-only checks of the ctypes wrapper (runtime/native_dense.py): library publication, the 64-row reuse lock's
record parsing and token-id conversion. No library, model or GPU needed (red-team 2026-10-26, findings 01.1 / 01.4 / 01.5)."""
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from runtime import native_dense  # noqa: E402


class _Fn:
    def __init__(self, ret=0):
        self.ret = ret

    def __call__(self, *args):
        return self.ret


class _FakeLib:
    """Accepts every signature except cdense_stream's, like a library whose setup fails half-way."""
    def __init__(self, _path):
        self.cdense_abi_version = _Fn(native_dense.ABI_VERSION)

    def __getattr__(self, name):
        if name == "cdense_stream":
            raise AttributeError(name)
        fn = _Fn()
        setattr(self, name, fn)
        return fn


def test_library_is_not_published_before_its_signatures(monkeypatch):
    monkeypatch.setattr(native_dense, "_lib", None)
    monkeypatch.setenv("CARTHAGE_DENSE_LIB", "fake")  # skips the build-stamp check
    monkeypatch.setattr(native_dense.ctypes, "CDLL", _FakeLib)
    with pytest.raises(AttributeError):
        native_dense._load_lib()
    assert native_dense._lib is None  # a partially configured library must never be cached


@pytest.mark.parametrize("exported", ["", "LAZY"])
def test_the_loader_asks_for_eager_kernel_modules_unless_one_is_exported(monkeypatch, exported):
    """N5 G539: set before the library is loaded (so before its first CUDA call); an exported value is kept."""
    seen = []

    class Lib(_FakeLib):
        def __init__(self, path):
            seen.append(os.environ.get("CUDA_MODULE_LOADING"))
            super().__init__(path)

    monkeypatch.setattr(native_dense, "_lib", None)
    monkeypatch.setenv("CARTHAGE_DENSE_LIB", "fake")
    monkeypatch.setenv("CUDA_MODULE_LOADING", exported)  # recorded first, so the teardown restores the caller's
    if not exported:
        monkeypatch.delenv("CUDA_MODULE_LOADING")
    monkeypatch.setattr(native_dense.ctypes, "CDLL", Lib)
    with pytest.raises(AttributeError):
        native_dense._load_lib()
    assert seen == [exported or "EAGER"]


@pytest.mark.parametrize("record", [[], {"lib_loaded_hash": None, "device_cc": 75}, "x", {"device_cc": 75}])
def test_malformed_validation_record_falls_back_to_512(tmp_path, record):
    path = tmp_path / "validated.json"
    path.write_text(json.dumps(record))
    align, why = native_dense.effective_reuse(64, identity_fn=lambda: {"lib_loaded_hash": "a" * 64, "device_cc": 75},
                                              validated_path=str(path))
    assert align == 512, why


def test_matching_validation_record_keeps_64(tmp_path):
    ident = {"lib_loaded_hash": "a" * 64, "device_cc": 75}
    path = tmp_path / "validated.json"
    path.write_text(json.dumps(ident))
    assert native_dense.effective_reuse(64, identity_fn=lambda: ident, validated_path=str(path))[0] == 64


@pytest.mark.parametrize("bad", [[1.9], ["7"], [1, 2.0]])
def test_non_integer_ids_rejected(bad):
    with pytest.raises(ValueError):
        native_dense.NativeDense._ids(bad, "token id")


def test_integer_ids_accepted():
    np = pytest.importorskip("numpy")
    assert native_dense.NativeDense._ids([1, np.int64(2), np.int32(3)], "token id") == [1, 2, 3]

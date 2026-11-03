"""tools/ec1v1_validate.py records the 64-row reuse identity only for the files the exactness suites actually loaded: a
failed suite, a changed hash, or a library / server swapped during the run and restored before the end (same hashes,
a new ctime) all leave no record. CPU only: the suites and the identity are stubbed."""
import os
import subprocess
import sys
import time

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import ec1v1_validate as v  # noqa: E402
from runtime import native_dense  # noqa: E402


@pytest.fixture
def setup(tmp_path, monkeypatch):
    lib, srv = tmp_path / "lib.so", tmp_path / "server"
    lib.write_bytes(b"lib")
    srv.write_bytes(b"srv")
    monkeypatch.setattr(native_dense, "LIB", str(lib))
    monkeypatch.setattr(v, "SERVER", srv)
    monkeypatch.setattr(v, "ROOT", tmp_path)
    monkeypatch.setattr(v, "identity", lambda: {"lib_loaded_hash": "h", "device_cc": 75, "server_sha256": "s"})
    import src_stamp
    monkeypatch.setattr(src_stamp, "check", lambda b: (True, "current"))
    return lib, srv, tmp_path / "results/step5/ec1v1/validated_identity.json"


def run_with(monkeypatch, during, rc=0):
    def fake(*a, **k):
        during()
        return subprocess.CompletedProcess(a, rc)
    monkeypatch.setattr(v.subprocess, "run", fake)


def test_a_clean_run_is_recorded(setup, monkeypatch):
    _, _, rec = setup
    run_with(monkeypatch, lambda: None)
    v.main()
    assert rec.exists()


def test_a_server_not_built_from_the_current_source_is_refused(setup, monkeypatch):
    _, srv, rec = setup
    import src_stamp
    monkeypatch.setattr(src_stamp, "check", lambda b: (False, "carthage-server.srcstamp missing") if b == srv else (True, ""))
    run_with(monkeypatch, lambda: pytest.fail("the suites ran for a stale server"))
    with pytest.raises(SystemExit, match="REFUSED: server: carthage-server.srcstamp missing"):
        v.main()
    assert not rec.exists()


def test_a_failed_suite_is_not_recorded(setup, monkeypatch):
    _, _, rec = setup
    run_with(monkeypatch, lambda: None, rc=1)
    with pytest.raises(SystemExit, match="FAIL"):
        v.main()
    assert not rec.exists()


@pytest.mark.parametrize("which", ["lib", "server"])
def test_a_swap_and_restore_during_the_run_is_refused(setup, monkeypatch, which):
    lib, srv, rec = setup
    f = lib if which == "lib" else srv

    def swap_and_restore():  # another file in place for the run, then the original back: equal hashes at the end
        time.sleep(0.05)  # ctime ticks at the kernel's coarse clock (ms): a real run lasts minutes
        os.rename(f, f.with_suffix(".orig"))
        f.write_bytes(b"other")
        os.replace(f.with_suffix(".orig"), f)
    run_with(monkeypatch, swap_and_restore)
    with pytest.raises(SystemExit, match="changed during the run"):
        v.main()
    assert not rec.exists()


def test_an_in_place_write_and_restore_is_refused(setup, monkeypatch):
    lib, _, rec = setup

    def rewrite():
        time.sleep(0.05)
        lib.write_bytes(b"other")
        lib.write_bytes(b"lib")
    run_with(monkeypatch, rewrite)
    with pytest.raises(SystemExit, match="changed during the run"):
        v.main()
    assert not rec.exists()

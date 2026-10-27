"""ROADMAP V1: release-gate plumbing (tools/release_gate.py), GPU-free. The byte-equality run itself is exercised by
`release_gate.py check` (reports/release/check-*.json), including a negative control that must FAIL."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import release_gate as rg  # noqa: E402

EXE = ROOT / "build/carthage-native"


def test_kernel_diff_names_changed_missing_and_new():
    assert rg.kernel_diff({"a": "1", "b": "2"}, {"a": "1", "b": "2"}) == []
    assert rg.kernel_diff({"a": "1", "b": "2"}, {"a": "9", "c": "3"}) == ["CHANGED a", "MISSING b", "NEW c"]


@pytest.mark.skipif(not EXE.is_file(), reason="native build missing")
def test_sass_hashes_cover_the_engine_and_are_stable():
    h = rg.sass_hashes(EXE)
    assert len(h) > 50 and all(len(v) == 64 for v in h.values())
    assert any("decode" in k for k in h)
    assert rg.sass_hashes(EXE) == h


def test_sass_parser_ignores_encodings_and_spacing(monkeypatch):
    text = ("\t\tFunction : _Z3fooPf\n"
            "        /*0000*/                   MOV R1, c[0x0][0x28] ;                 /* 0x00000a0000017a02 */\n"
            "        /*0010*/   EXIT ;  /* 0x000000000000794d */\n")
    other = text.replace("0x00000a0000017a02", "0x1111111111111111").replace("MOV R1,", "MOV  R1,")
    changed = text.replace("c[0x0][0x28]", "c[0x0][0x2c]")

    class R:
        def __init__(self, s):
            self.stdout = s
    for t, same in ((other, True), (changed, False)):
        monkeypatch.setattr(rg.subprocess, "run", lambda *a, s=text, **k: R(s))
        h0 = rg.sass_hashes("x")
        monkeypatch.setattr(rg.subprocess, "run", lambda *a, s=t, **k: R(s))
        assert (rg.sass_hashes("x") == h0) is same


def test_sass_parser_refuses_an_empty_disassembly(monkeypatch):
    monkeypatch.setattr(rg.subprocess, "run", lambda *a, **k: type("R", (), {"stdout": "Fatbin elf code:\n"})())
    with pytest.raises(SystemExit):
        rg.sass_hashes("x")


@pytest.mark.parametrize("tag", ["../x", "a b", "", "x/y"])
def test_freeze_refuses_unsafe_tags(tag):
    with pytest.raises(SystemExit):
        rg.freeze(tag)


def fake_release(tmp_path, monkeypatch):
    monkeypatch.setattr(rg, "RELEASES", tmp_path / "releases")
    monkeypatch.setattr(rg, "REPORTS", tmp_path / "reports")
    monkeypatch.setattr(rg, "ROOT", tmp_path)
    d = tmp_path / "releases/r0"
    d.mkdir(parents=True)
    (tmp_path / "reports").mkdir()
    for b in rg.BINS:
        (d / b).write_bytes(b"binary " + b.encode())
    man = json.dumps({"files": {b: rg.sha(d / b) for b in rg.BINS}, "kernels": {}, "frozen": "2026-10-27T00:00:00"})
    (d / "manifest.json").write_text(man)
    (tmp_path / "reports/r0.json").write_text(man)
    return d


def test_release_refuses_a_modified_frozen_binary(tmp_path, monkeypatch):
    d = fake_release(tmp_path, monkeypatch)
    rg.release("r0")
    (d / "carthage-native").write_bytes(b"tampered")
    with pytest.raises(SystemExit, match="modified"):
        rg.release("r0")


def test_release_refuses_a_rewritten_local_manifest(tmp_path, monkeypatch):
    d = fake_release(tmp_path, monkeypatch)
    (d / "carthage-native").write_bytes(b"tampered")
    m = json.loads((d / "manifest.json").read_text())
    m["files"]["carthage-native"] = rg.sha(d / "carthage-native")
    (d / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(SystemExit, match="committed"):
        rg.release("r0")


def test_freeze_refuses_a_tag_with_a_committed_manifest(tmp_path, monkeypatch):
    fake_release(tmp_path, monkeypatch)
    import shutil
    shutil.rmtree(tmp_path / "releases/r0")  # a fresh checkout: releases/ is not committed
    with pytest.raises(SystemExit, match="frozen once"):
        rg.freeze("r0")


def test_freeze_refuses_an_existing_tag(tmp_path, monkeypatch):
    fake_release(tmp_path, monkeypatch)
    with pytest.raises(SystemExit, match="frozen once"):
        rg.freeze("r0")


def test_latest_tag_is_the_last_frozen(tmp_path, monkeypatch):
    monkeypatch.setattr(rg, "RELEASES", tmp_path)
    for tag, when in (("b", "2026-10-02"), ("a", "2026-10-03")):
        (tmp_path / tag).mkdir()
        (tmp_path / tag / "manifest.json").write_text(json.dumps({"frozen": when}))
    assert rg.latest_tag() == "a"


def test_gated_accepts_only_recorded_kernel_sets(tmp_path, monkeypatch):
    monkeypatch.setattr(rg, "REPORTS", tmp_path)
    monkeypatch.setattr(rg, "GATED", tmp_path / "gated.json")
    build = tmp_path / "build"
    build.mkdir()
    for b in rg.BINS:
        (build / b).write_bytes(b"x")
    kernels = {"carthage-native": {"k1": "a"}, "libcarthage_dense.so": {"k1": "a", "k2": "b"}}
    monkeypatch.setattr(rg, "sass_hashes", lambda p: dict(kernels[Path(p).name]))
    assert "no gated build" in rg.gated(build)
    rg.record_gated("freeze r0", "c0", {b: rg.kernels_digest(h) for b, h in kernels.items()})
    assert rg.gated(build) is None
    kernels["libcarthage_dense.so"]["k2"] = "changed"  # the served library's kernels changed since the gate
    assert "match no gated build" in rg.gated(build)
    rg.record_gated("check vs r0", "c1", {b: rg.kernels_digest(h) for b, h in kernels.items()})
    assert rg.gated(build) is None and len(json.loads((tmp_path / "gated.json").read_text())) == 2
    (build / "libcarthage_dense.so").unlink()  # one binary alone never matches
    assert "missing" in rg.gated(build)

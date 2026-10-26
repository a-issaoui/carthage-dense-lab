"""bench/baselines harness: the guards added after the 2026-10-26 Codex red-team (no GPU needed)."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench/baselines"))

import run  # noqa: E402
import score_llamacpp  # noqa: E402


def test_declared_cap_is_numeric_and_within_the_machine_cap(monkeypatch):
    monkeypatch.setenv("VRAM_KILL_MB", "3400")
    assert run.declared_cap() == 3400
    for bad in ("garbage", "", "0", "-5", str(run.CAP_MIB + 1)):
        monkeypatch.setenv("VRAM_KILL_MB", bad)
        with pytest.raises(SystemExit):
            run.declared_cap()
    monkeypatch.delenv("VRAM_KILL_MB")
    with pytest.raises(SystemExit):
        run.declared_cap()


def test_file_sha_rehashes_a_file_replaced_with_the_same_size_and_mtime(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "SHA_CACHE", tmp_path / "cache.json")
    f = tmp_path / "artifact.bin"
    f.write_bytes(b"a" * 64)
    st = f.stat()
    first = run.file_sha(f)
    new = tmp_path / "new.bin"
    new.write_bytes(b"b" * 64)
    os.replace(new, f)  # a new inode with the old size and mtime
    os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert run.file_sha(f) != first


def test_artifact_identity_refuses_an_empty_artifact(tmp_path):
    with pytest.raises(SystemExit):
        run.artifact_identity(tmp_path)


def test_session_of_tells_a_child_session_apart():
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
    try:
        assert run.session_of(child.pid) == child.pid
        assert run.session_of(os.getpid()) != child.pid
    finally:
        child.kill()
        child.wait()
    assert run.session_of(child.pid) is None


def test_llama_perplexity_logits_file_is_removed_after_a_failed_run(tmp_path, monkeypatch):
    tmpdir = tmp_path / "tmp"
    tmpdir.mkdir()
    fake = tmp_path / "bin"
    fake.mkdir()
    exe = fake / "llama-perplexity"
    # writes the --kl-divergence-base file (the argument after the flag), then fails
    exe.write_text("#!/bin/sh\nwhile [ $# -gt 0 ]; do [ \"$1\" = --kl-divergence-base ] && echo x > \"$2\"; shift; done\n"
                   "exit 3\n")
    exe.chmod(0o755)
    monkeypatch.setattr(score_llamacpp.tempfile, "gettempdir", lambda: str(tmpdir))
    monkeypatch.setattr(sys, "argv", ["score_llamacpp.py", str(fake), "model.gguf", "qwen3-0.6b",
                                      str(tmp_path / "out.json")])
    with pytest.raises(SystemExit, match="rc=3"):
        score_llamacpp.main()
    assert list(tmpdir.iterdir()) == []


def test_unattributed_gpu_pids_fail_closed(tmp_path):
    csv = tmp_path / "apps.csv"
    csv.write_text("2026/10/26 05:00:00.000, 101, 500\n2026/10/26 05:00:00.100, 202, 20\nNo running processes found\n")
    assert run.unattributed(csv, own={"101"}, seen=set()) == ["202"]
    assert run.unattributed(csv, own={"101"}, seen={"202"}) == []


def test_watch_foreign_polls_before_its_first_wait(monkeypatch):
    import threading
    monkeypatch.setattr(run, "gpu_busy", lambda: [str(os.getpid())])
    stop, seen, own = threading.Event(), set(), set()
    stop.set()  # already stopped: only the immediate poll runs
    run.watch_foreign(run.session_of(os.getpid()), stop, seen, own)
    assert own == {str(os.getpid())} and seen == set()


def test_ppl_from_score_refuses_a_run_that_was_not_accepted(tmp_path):
    d = tmp_path / "r1"
    d.mkdir()
    (d / "driver.jsonl").write_text("")
    script = ROOT / "bench/baselines/ppl_from_score.py"
    for meta in (None, '{"rc": "OOM_OVER_CAP"}'):
        if meta:
            (d / "run.json").write_text(meta)
        r = subprocess.run([sys.executable, str(script), str(d / "driver.jsonl"), "qwen3-0.6b", str(tmp_path / "o.json")],
                           cwd=script.parent, capture_output=True, text=True)
        assert r.returncode != 0 and "not an accepted run" in r.stderr
    assert not (tmp_path / "o.json").exists()

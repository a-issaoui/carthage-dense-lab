"""bench/baselines harness: the guards added after the 2026-10-26 Codex red-team (no GPU needed)."""
import json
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
    assert str(os.getpid()) in own and seen == set()  # (own also holds the rest of this session, from the /proc scan)


def test_a_session_process_shorter_than_the_gpu_poll_is_attributed(monkeypatch):
    """The 2026-10-28 smoke rows of fast artifacts: an engine that lived < 1 s was never seen by the GPU poll, so
    apps.csv's sample of it failed closed as unattributed. The 50 ms session scan attributes it; foreign stays foreign."""
    import threading
    import time
    monkeypatch.setattr(run, "gpu_busy", lambda: [])  # the GPU poll misses it entirely
    lead = subprocess.Popen([sys.executable, "-c", "import subprocess, sys, time; time.sleep(0.3); "
                             "subprocess.run([sys.executable, '-c', 'import time; time.sleep(0.4)']); time.sleep(5)"],
                            start_new_session=True)
    outsider = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(5)"], start_new_session=True)
    stop, seen, own = threading.Event(), set(), set()
    w = threading.Thread(target=run.watch_foreign, args=(lead.pid, stop, seen, own))
    w.start()
    try:
        time.sleep(1.2)  # the grandchild has come and gone between two GPU polls
        stop.set()
        w.join()
        kids = own - {str(lead.pid)}
        assert str(lead.pid) in own and len(kids) == 1 and str(outsider.pid) not in own
    finally:
        for p in (lead, outsider):
            p.kill()
            p.wait()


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


class _FakeAdapter:
    """Records every gen call; 128 tokens at 1 ms steps after a 10 ms first token."""
    def __init__(self):
        self.calls = []

    def info(self):
        return {"engine": "fake"}

    def gen(self, ids, n, sample=None):
        self.calls.append((len(ids), sample))
        return [0.010 + 0.001 * i for i in range(n)], list(range(n))


def _drive(workload, tmp_path, monkeypatch):
    import json
    import driver
    monkeypatch.setattr(driver, "steady", lambda fn, metric: ([metric(fn())], True))  # one warm-up, no 60 s wait
    man = {"w1": [list(range(512)), list(range(1000, 1512)), list(range(2000, 2512))]}
    ad, out = _FakeAdapter(), tmp_path / "d.jsonl"
    driver.run(ad, "fake", {}, man, workload, str(out), 2)
    return ad, [json.loads(line) for line in open(out)]


def test_w128_times_the_first_128_tokens_of_each_w1_passage(tmp_path, monkeypatch):
    ad, rows = _drive("w128", tmp_path, monkeypatch)
    timed = [r for r in rows if r["kind"] == "w128"]
    assert len(timed) == 6 and {r["prompt_tokens"] for r in timed} == {128}
    assert all(n == 128 and s is None for n, s in ad.calls)  # greedy
    assert abs(timed[0]["ttft"] - 0.010) < 1e-12 and abs(timed[0]["decode"] - 1000.0) < 1e-6


def test_w1s_samples_at_the_matrix_settings_with_a_seed_per_run_and_passage(tmp_path, monkeypatch):
    ad, rows = _drive("w1s", tmp_path, monkeypatch)
    seeds = [s[2] for n, s in ad.calls[1:]]  # after the warm-up
    assert all(s[:2] == (0.7, 0.9) for _, s in ad.calls)
    assert seeds == [1000, 1001, 1002, 1010, 1011, 1012]
    assert [r["prompt_tokens"] for r in rows if r["kind"] == "w1s"] == [512] * 6


def test_the_session_adapter_cannot_be_asked_to_sample():
    import inspect
    import adapter_carthage
    import adapter_carthage_lib
    import adapter_llamacpp
    assert "sample" not in inspect.signature(adapter_carthage.Adapter.gen).parameters  # w1s fails loudly there
    for a in (adapter_carthage_lib, adapter_llamacpp):
        assert "sample" in inspect.signature(a.Adapter.gen).parameters


def test_identity_hashes_the_artifact_the_adapter_runs(tmp_path, monkeypatch):
    (tmp_path / "build").mkdir()
    (tmp_path / "build/carthage-native").write_bytes(b"bin")
    monkeypatch.setattr(run, "ROOT", tmp_path)
    monkeypatch.setattr(run, "sh", lambda cmd: "")
    ident = run.engine_identity("/usr/bin/python3", {}, "carthage", "carthage")  # no library built: not needed
    assert ident["carthage_bin_sha256"] == run.file_sha(tmp_path / "build/carthage-native") and "carthage_lib" not in ident
    (tmp_path / "build/carthage-native").unlink()
    (tmp_path / "build/libcarthage_dense.so").write_bytes(b"lib")
    ident = run.engine_identity("/usr/bin/python3", {}, "carthage-lib", "carthage_lib")
    assert ident["carthage_lib_sha256"] == run.file_sha(tmp_path / "build/libcarthage_dense.so") and "carthage_bin" not in ident


def test_a_tag_holding_another_length_is_named_in_the_refusal(tmp_path, monkeypatch):
    # N1 E1: run directories are keyed by workload type, so a 16k row under an 8k row's tag collided; say so
    monkeypatch.setattr(run, "RUNS", tmp_path)
    monkeypatch.setenv("VRAM_KILL_MB", "3400")
    engine = next(iter(run.ENGINES))
    cell = next(iter(run.ENGINES[engine][2])) if isinstance(run.ENGINES[engine][2], dict) else "cell"
    held = tmp_path / engine / cell / "wlong" / "t"
    held.mkdir(parents=True)
    (held / "run.json").write_text(json.dumps({"workload": "wlong:8192"}))
    monkeypatch.setattr(sys, "argv", ["run.py", engine, cell, "wlong:16384", "t", "{}"])
    with pytest.raises(SystemExit, match=r"holds wlong:8192, not wlong:16384"):
        run.main()


def test_full_offload_llamacpp_entries_default_to_the_tuned_config():
    """N5 G181: queue 54 passed '{}' and timed llama.cpp at the adapter's fa off / ub 512 (the anchor 0.902 of its
    tuned October row); every full-offload llama.cpp entry now carries campaign.sh's frozen tuned config itself."""
    import engines
    tuned = json.loads((ROOT / "bench/baselines/campaign.sh").read_text().split("LLAMA='", 1)[1].split("'", 1)[0])
    assert engines.LLAMA_TUNED == tuned
    full = {e: v for e, v in run.ENGINES.items() if v[1] == "llamacpp" and "ngl" not in v[3]}
    assert {"llamacpp-q4km", "llamacpp-q4km-q25-1.5b", "llamacpp-q4km-q25-3b"} <= set(full)
    for e, v in full.items():
        assert {k: v[3].get(k) for k in tuned} == tuned, e


def test_run_timeout_defaults_and_a_declared_timeout_is_validated():
    # N5 G211: the 7200 s cap cut llama.cpp's 7B GSM8K D at 236 / 619 items; a long run declares its own budget
    assert run.run_timeout("tune", {}) == 900
    assert run.run_timeout("w1", {}) == 7200
    cfg = {"timeout_s": 25200}
    assert run.run_timeout("gsm8k:x.json", cfg) == 25200
    assert "timeout_s" not in cfg  # the driver and adapters never see it
    for bad in (0, 59, 86401, "3600", 1.5, True):
        with pytest.raises(SystemExit):
            run.run_timeout("w1", {"timeout_s": bad})

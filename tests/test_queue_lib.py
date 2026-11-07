"""research/n5/queue_lib.sh (N5 E43 / E44 / E40): the shared preflight's checks refuse what they promise. CPU only: each
check runs alone in bash, on a scratch git repository or scratch model files; nothing touches the GPU."""
import hashlib
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIB = ROOT / "research/n5/queue_lib.sh"


def run(check: str, cwd: Path, log: Path, env: dict | None = None) -> tuple[int, str]:
    script = f'. "{LIB}"; LOG="{log}"; {check}; echo PASSED'
    e = {k: v for k, v in os.environ.items() if k != "CARTHAGE_LOCKDIR"}
    e.update(env or {})
    r = subprocess.run(["bash", "-c", script], cwd=cwd, env=e, capture_output=True, text=True, timeout=60)
    return r.returncode, (r.stdout + (log.read_text() if log.exists() else ""))


def git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


def test_the_lock_must_be_the_shared_one(tmp_path):
    log = tmp_path / "q.log"
    home = os.environ["HOME"]
    assert run("ql_check_lock", tmp_path, log)[0] == 0
    assert run("ql_check_lock", tmp_path, log, {"CARTHAGE_LOCKDIR": f"{home}/.cache/carthage/measuring/"})[0] == 0
    rc, out = run("ql_check_lock", tmp_path, log, {"CARTHAGE_LOCKDIR": str(tmp_path / "other")})
    assert rc == 1 and "E44" in out and "PASSED" not in out
    rc, out = run("realpath() { return 1; }; ql_check_lock", tmp_path, log, {"CARTHAGE_LOCKDIR": "/x"})  # Codex #6
    assert rc == 1 and "could not be resolved" in out


def test_models_must_match_their_pinned_hash(tmp_path):
    log, m = tmp_path / "q.log", tmp_path / "cbin"
    m.mkdir()
    (m / "a.cbin").write_bytes(b"model a")
    pins = tmp_path / "models.sha256"
    pins.write_text(f"{hashlib.sha256(b'model a').hexdigest()}  a.cbin\n")
    pre = f'M="{m}"; QL_MODELS="{pins}"'
    assert run(f'{pre}; ql_check_models "a"', tmp_path, log)[0] == 0
    assert run(f'{pre}; ql_check_models ""', tmp_path, log)[0] == 0  # a queue that measures no model names none
    rc, out = run(f'{pre}; ql_check_models "a b"', tmp_path, log)
    assert rc == 1 and "b has no pinned sha256" in out
    (m / "a.cbin").write_bytes(b"model a, replaced")
    rc, out = run(f'{pre}; ql_check_models "a"', tmp_path, log)
    assert rc == 1 and "is not the pinned model" in out


def test_the_tree_check_sees_untracked_ignored_and_renamed_files(tmp_path):
    repo, log = tmp_path / "repo", tmp_path / "q.log"
    for d in ("tests", "tools", "research/n5/results"):
        (repo / d).mkdir(parents=True)
    (repo / "tools/a.py").write_text("x = 1\n")
    (repo / "research/n5/results/keep.log").write_text("ok\n")
    git(repo, "init", "-q")
    git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "add", ".")
    git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init")
    assert run("ql_check_tree", repo, log)[0] == 0
    (repo / "research/n5/results/new.log").write_text("results may change\n")
    assert run("ql_check_tree", repo, log)[0] == 0
    (repo / "tests/test_x.py").write_text("")
    rc, out = run("ql_check_tree", repo, log)
    assert rc == 1 and "tests/test_x.py" in out
    (repo / "tests/test_x.py").unlink()
    git(repo, "mv", "tools/a.py", "research/n5/results/a.py")
    rc, out = run("ql_check_tree", repo, log)
    assert rc == 1 and "tools/a.py" in out  # --no-renames: the source side of a rename into results is seen
    git(repo, "reset", "-q", "--hard")
    (repo / ".git/info/exclude").write_text("tests/conftest_local.py\n")
    (repo / "tests/conftest_local.py").write_text("")
    rc, out = run("ql_check_tree", repo, log)
    assert rc == 1 and "ignored source: tests/conftest_local.py" in out
    (repo / "tests/conftest_local.py").unlink()
    (repo / ".git/info/exclude").write_text("tests/caf\u00e9.py\n")  # Codex lib r1 #7: git C-quotes non-ASCII names
    (repo / "tests/caf\u00e9.py").write_text("")
    rc, out = run("ql_check_tree", repo, log)
    assert rc == 1 and "caf\u00e9.py" in out
    (repo / "tests/caf\u00e9.py").unlink()
    odd = repo / "outside research/n5/results"  # Codex lib r1 #2: a path with a space ending like an allowed one
    odd.mkdir(parents=True)
    (odd / "fake").write_text("")
    rc, out = run("ql_check_tree", repo, log)
    assert rc == 1 and "outside research/n5/results/fake" in out
    (odd / "fake").unlink()
    assert run("ql_check_tree", repo, log)[0] == 0
    (repo / ".git/index").write_bytes(b"not an index")  # Codex lib r1 #3: git fails: never a clean tree
    rc, out = run("ql_check_tree", repo, log)
    assert rc == 1 and "PASSED" not in out


def test_the_idle_wait_always_probes_and_probes_again_at_the_deadline(tmp_path):
    """Codex lib r1 #1 / #5: --wait-s 0 still probes; a process gone by the deadline is not a refusal."""
    log, n = tmp_path / "q.log", tmp_path / "n"
    rc, out = run("ql_pids() { echo 4242; }; ql_wait_idle 0", tmp_path, log)
    assert rc == 1 and "foreign GPU processes after 0 s: 4242" in out
    once = f'ql_pids() {{ if [ -e "{n}" ]; then echo; else touch "{n}"; echo 4242; fi; }}'
    assert run(f"{once}; ql_wait_idle 1", tmp_path, log)[0] == 0
    rc, out = run("ql_pids() { return 1; }; ql_wait_idle 5", tmp_path, log)
    assert rc == 1 and "probe failed" in out
    assert run("ql_pids() { echo; }; ql_wait_idle 08", tmp_path, log)[0] == 0  # Codex lib r2 #3
    rc, out = run("ql_wait_idle 1x", tmp_path, log)
    assert rc == 1 and "whole number" in out


def test_an_option_without_its_value_refuses(tmp_path):
    """Codex lib r1 #4: '--models' last on the line used to loop forever."""
    rc, out = run("preflight --models", tmp_path, tmp_path / "q.log")
    assert rc == 1 and "needs a value" in out


def test_tree_check_without_git_exits_2(tmp_path, monkeypatch):
    """Codex lib r2 #4: a missing git binary is 'git cannot answer' (2), never a traceback or a clean tree."""
    import sys
    sys.path.insert(0, str(ROOT / "tools"))
    import tree_check
    monkeypatch.setenv("PATH", str(tmp_path))
    assert tree_check.main() == 2


def test_settle_waits_for_the_load_and_logs_it(tmp_path):
    """N5 E67: a timed row waits for the load average; it logs the wait, or 'disturbed' when the load never falls."""
    log = tmp_path / "q.log"
    rc, out = run("QL_IDLE_LOAD=1000; settle", tmp_path, log)
    assert rc == 0 and "settle: load" in out and "after 0 s" in out
    rc, out = run("QL_IDLE_LOAD=-2; sleep() { SECONDS=$((SECONDS + 700)); }; settle || echo DISTURBED", tmp_path, log)
    assert rc == 0 and "disturbed" in out and "DISTURBED" in out  # never below -1: gives up, returns 1


def test_every_queue_area_starts_with_the_inventory_tests():
    """N5 E65: the inventory tests exist (a renamed one would silently drop out of every queue's area step)."""
    r = subprocess.run(["bash", "-c", f'. "{LIB}"; echo $QL_AREA'], capture_output=True, text=True, check=True)
    files = r.stdout.split()
    assert "tests/test_knobs.py" in files and all((ROOT / f).exists() for f in files), files


def test_a_step_keeps_its_own_rc_beside_the_sticky_one(tmp_path):
    """N5 E78: st stays 1 after any failed step (the queue's rc); ql_rc is the last step's own, which a correctness gate
    reads (queue 43: a failed drill stopped it at a release gate that had passed)."""
    rc, out = run(f'R="{tmp_path}"; step a a.log false; echo "after a: $st $ql_rc"; step b b.log true; '
                  'echo "after b: $st $ql_rc"', ROOT, tmp_path / "q.log")
    assert rc == 0 and "after a: 1 1" in out and "after b: 1 0" in out


def test_models_need_their_directory(tmp_path):
    """N5 E83: without M the model check names the missing directory, not a hash mismatch."""
    rc, out = run('unset M; ql_check_models "qwen2.5-0.5b-rtn-w4g64"', tmp_path, tmp_path / "q.log")
    assert rc == 1 and "M (the models directory) is not set" in out and "PASSED" not in out

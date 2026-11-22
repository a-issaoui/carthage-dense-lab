"""tools/claude_code.py (N5 G402): the launcher runs the E2E harness's own serve command and client environment."""
import importlib.util
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("claude_code", ROOT / "tools/claude_code.py")
assert SPEC and SPEC.loader
cc = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cc)
e2e1 = cc.harness()


def test_serve_is_the_harness_command_under_the_lock(tmp_path, monkeypatch):
    """The served command is the one the E2E rows record in server_startup, behind the measuring lock."""
    cmd, env = cc.serve(e2e1, tmp_path, 8765, e2e1.MAX_LEN_30B)
    assert cmd[1:4] == [str(ROOT / "tools/measuring_lock.py"), "run", "--"]

    class Launched(Exception):
        pass

    def popen(c, **kw):
        raise Launched(c, kw["env"])

    monkeypatch.setattr(e2e1.subprocess, "Popen", popen)
    monkeypatch.setattr(e2e1, "gpu_lock_held", lambda: True)  # a row under `measuring_lock.py run`, mocked
    try:
        e2e1.start_server("30b", tmp_path, 8765, "")
    except Launched as x:
        row_cmd, row_env = x.args
    assert cmd[4:] == row_cmd[row_cmd.index(str(e2e1.SERVER)):]
    assert env == {k: row_env[k] for k in ("VRAM_KILL_MB", "CARTHAGE_ROPE_TABLE")}


def test_key_is_random_private_and_kept(tmp_path):
    key = cc.key_file(tmp_path / "state")
    assert stat.S_IMODE(key.stat().st_mode) == 0o600 and len(key.read_text().strip()) >= 32
    assert key.read_text() != e2e1.KEY + "\n" and cc.key_file(tmp_path / "state").read_text() == key.read_text()


def test_short_window_needs_no_sidecar(tmp_path):
    cmd, env = cc.serve(e2e1, tmp_path, 1, 4096)
    assert cmd[cmd.index("--max-len") + 1] == "4096" and "CARTHAGE_ROPE_TABLE" not in env


def test_client_is_the_measured_one(tmp_path, monkeypatch):
    monkeypatch.setattr(cc.shutil, "which", lambda name: "/bin/zsh")
    cmd, env = cc.client(e2e1, tmp_path, 8765, 24576, ["-p", "hi"])
    assert cmd == ["claude", "--bare", "--tools", "Bash,Read,Edit", "--append-system-prompt", e2e1.TERSE, "-p", "hi"]
    row = e2e1.claude_env(tmp_path / "home", 8765, 24576)
    side = ("CLAUDE_CODE_ENABLE_AWAY_SUMMARY", "CLAUDE_CODE_ENABLE_PROMPT_SUGGESTION", "CLAUDE_CODE_DISABLE_TERMINAL_TITLE")
    assert (env[side[0]], env[side[1]], env[side[2]]) == ("0", "false", "1")  # G412: interactive side generations off
    assert {k: v for k, v in env.items() if k not in ("ANTHROPIC_AUTH_TOKEN", "SHELL", "ZDOTDIR", *side)} == {
        k: v for k, v in row.items() if k in env and k != "ANTHROPIC_AUTH_TOKEN"}
    assert env["ANTHROPIC_AUTH_TOKEN"] == cc.key_file(tmp_path).read_text().strip()
    assert env["SHELL"] == "/bin/zsh" and (Path(env["ZDOTDIR"]) / ".zshenv").read_text() == e2e1.ZSHENV


def test_dry_run_starts_nothing_and_hides_the_key(tmp_path):
    env = {**os.environ, "XDG_STATE_HOME": str(tmp_path), "ANTHROPIC_AUTH_TOKEN": "real"}
    for mode in ("serve", "run"):
        r = subprocess.run([sys.executable, str(ROOT / "tools/claude_code.py"), "--dry-run", mode], env=env,
                           capture_output=True, text=True, timeout=60)
        assert r.returncode == 0, r.stderr
        assert (tmp_path / "carthage/claude_code/key").read_text().strip() not in r.stdout
    assert "claude --bare" in r.stdout and "ANTHROPIC_BASE_URL=http://127.0.0.1:8765" in r.stdout


def test_inherited_environment_drops_redirects(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "real")
    monkeypatch.setenv("CARTHAGE_KV_ELASTIC", "0")
    monkeypatch.setenv("CLAUDE_CODE_MAX_CONTEXT_TOKENS", "8192")
    monkeypatch.setenv("CLAUDE_CODE_AUTO_COMPACT_WINDOW", "8192")
    assert not [k for k in cc.inherited() if k.startswith(("ANTHROPIC_", "CARTHAGE_")) or "COMPACT" in k
                or k == "CLAUDE_CODE_MAX_CONTEXT_TOKENS"]


def test_what_follows_run_is_claudes(tmp_path):
    """Option names the launcher also has are not consumed after the mode."""
    env = {**os.environ, "XDG_STATE_HOME": str(tmp_path)}
    r = subprocess.run([sys.executable, str(ROOT / "tools/claude_code.py"), "--port", "9000", "env", "-p", "hi",
                        "--port", "1", "--dry-run", "--window", "7"], env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert r.stdout.rstrip().endswith("-p hi --port 1 --dry-run --window 7")
    assert "127.0.0.1:9000" in r.stdout and f"CLAUDE_CODE_MAX_CONTEXT_TOKENS={e2e1.declared_window(e2e1.MAX_LEN_30B)}" in r.stdout


def test_a_loose_or_empty_key_is_refused(tmp_path):
    for text, mode in (("x" * 40 + "\n", 0o644), ("", 0o600)):
        (tmp_path / "key").write_text(text)
        os.chmod(tmp_path / "key", mode)
        with pytest.raises(SystemExit):
            cc.key_file(tmp_path)


def test_concurrent_first_use_gives_one_key(tmp_path):
    code = ("import importlib.util, sys; from pathlib import Path; "
            "s = importlib.util.spec_from_file_location('cc', sys.argv[1]); m = importlib.util.module_from_spec(s); "
            "s.loader.exec_module(m); print(m.key_file(Path(sys.argv[2])).read_text().strip())")
    ps = [subprocess.Popen([sys.executable, "-c", code, str(ROOT / "tools/claude_code.py"), str(tmp_path / "s")],
                           stdout=subprocess.PIPE, text=True) for _ in range(8)]
    keys = {p.communicate(timeout=60)[0].strip() for p in ps}
    assert all(p.returncode == 0 for p in ps) and len(keys) == 1 and len(next(iter(keys))) >= 32
    assert [x.name for x in (tmp_path / "s").iterdir()] == ["key"]


def test_no_zsh_refuses(tmp_path, monkeypatch):
    monkeypatch.setattr(cc.shutil, "which", lambda name: None)
    with pytest.raises(SystemExit):
        cc.client(e2e1, tmp_path, 1, 4096, [])


def test_g408_a_small_window_is_said(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cc.shutil, "which", lambda name: "/bin/zsh")
    _, env = cc.client(e2e1, tmp_path, 8765, 8192, [])
    assert "CLAUDE_CODE_MAX_CONTEXT_TOKENS" not in env and "too small" in capsys.readouterr().err
    _, env = cc.client(e2e1, tmp_path, 8765, 24576, [])
    assert int(env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"]) == e2e1.declared_window(24576) and not capsys.readouterr().err


def test_g408_another_client_version_is_said():
    assert cc.version_notice(e2e1, f"{e2e1.TRACED_CLIENT} (Claude Code)\n") == ""
    assert "2.2.0 is installed" in cc.version_notice(e2e1, "2.2.0 (Claude Code)")
    assert "version unknown" in cc.version_notice(e2e1, "")


def test_g770_kat_is_the_reference_rows_server_and_client(tmp_path, monkeypatch):
    """--model kat: the server command of the KAT rows (serve_kat, thinking off, the stagnation note the reference
    rows pass) under the lock, and the client with the reference variant's text; the 30B stays the default."""
    cmd, env = cc.serve(e2e1, tmp_path, 8765, e2e1.MAX_LEN_KAT, "kat")
    row, row_env = e2e1.serve_kat(cc.key_file(tmp_path), 8765, e2e1.MAX_LEN_KAT, "off")
    assert cmd[1:4] == [str(ROOT / "tools/measuring_lock.py"), "run", "--"]
    assert cmd[4:] == [*row, "--stagnation-note", "on", "--repeat-turn-results", "same"] and env == row_env  # N5 G771
    monkeypatch.setattr(cc.shutil, "which", lambda name: "/bin/zsh")
    got, cenv = cc.client(e2e1, tmp_path, 8765, e2e1.MAX_LEN_KAT, ["-p", "hi"], "kat")
    measured = e2e1.claude_cmd("claude", "hi", tmp_path / "s", e2e1.parse_variant(cc.KAT_VARIANT))
    text = measured[measured.index("--append-system-prompt") + 1]
    assert got == ["claude", "--bare", "--tools", "Bash,Read,Edit", "--append-system-prompt", text, "-p", "hi"]
    assert e2e1.LESSONS in text and e2e1.TERSE in text
    assert cenv["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] == e2e1.claude_env(tmp_path / "home", 8765, e2e1.MAX_LEN_KAT)[
        "CLAUDE_CODE_MAX_CONTEXT_TOKENS"]
    assert cc.serve(e2e1, tmp_path, 8765, e2e1.MAX_LEN_30B)[0][4:] == e2e1.serve_30b(
        cc.key_file(tmp_path), 8765, e2e1.MAX_LEN_30B)[0]


def test_g770_the_model_option(tmp_path):
    env = {**os.environ, "XDG_STATE_HOME": str(tmp_path)}
    run = lambda *a: subprocess.run([sys.executable, str(ROOT / "tools/claude_code.py"), "--dry-run", *a], env=env,  # noqa: E731
                                    capture_output=True, text=True, timeout=60)
    kat, old = run("--model", "kat", "serve"), run("serve")
    assert kat.returncode == 0 and "kat-dev-g64s.cbin" in kat.stdout and "--max-len 32768" in kat.stdout, kat.stderr
    assert "--stagnation-note on --repeat-turn-results same" in kat.stdout and "kat" not in old.stdout.lower()
    assert run("--model", "other", "serve").returncode == 2

#!/usr/bin/env python3
"""Claude Code on the Qwen3-Coder-30B-A3B or KAT-Coder-V2.5-Dev (--model kat) served by Carthage, in the configuration the E2E rows measure (N5 G402).

  python3 tools/claude_code.py serve            serve the 30B on loopback under the measuring lock (foreground)
  python3 tools/claude_code.py run [ARGS ...]   start `claude` against it; ARGS go to claude (e.g. -p "a prompt")
  python3 tools/claude_code.py env              print the client's environment and command instead of running it

The launcher's own options (--model, --port, --window, --dry-run) come before the mode; what follows `run` is claude's.

The serve command and the client's environment are the E2E harness's own definitions
(research/n5/results/claude_backend/e2e1/e2e1.py: serve_30b, client_env, CLIENT_FLAGS, TERSE), so what a user runs is
what the rows measured. docs/CLAUDE_CODE.md states the profile and its numbers.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import importlib.util
import os
import secrets
import shlex
import shutil
import stat
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PORT = 8765
# N5 G770: KAT as the reference rows serve it (results/n37/gptq/queue_taskrow.sh: row g64s_w32) and prompt it
# N5 G771: plus the result-aware repeat breaker, without which a command polled 100 times is ended at the fifth
# answer (results/n37/g769_caps; its targeted run: results/n37/t1_results); the server default stays ignore
KAT_SERVER_ARGS = ["--stagnation-note", "on", "--repeat-turn-results", "same"]
KAT_VARIANT = "run,short,terse,validator,selfcheck,lessons,free"


def harness() -> Any:
    spec = importlib.util.spec_from_file_location("e2e1", ROOT / "research/n5/results/claude_backend/e2e1/e2e1.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def state_dir() -> Path:
    return Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state") / "carthage/claude_code"


def key_file(state: Path) -> Path:
    """The loopback server's key: random, made once, readable by its owner only."""
    path = state / "key"
    if not path.exists():
        state.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=state, prefix="key.")  # mode 0600; linked only when complete, never over a key
        with os.fdopen(fd, "w") as f:
            f.write(secrets.token_urlsafe(32) + "\n")
        try:
            os.link(tmp, path)
        except FileExistsError:  # a concurrent first use made it: that key is the one
            pass
        os.unlink(tmp)
    if stat.S_IMODE(path.stat().st_mode) & 0o077 or len(path.read_text().strip()) < 32:
        raise SystemExit(f"claude_code: {path} is readable by others or not a key: delete it and start again")
    return path


def serve(e: Any, state: Path, port: int, window: int, model: str = "30b") -> tuple[list[str], dict[str, str]]:
    if model == "kat":
        cmd, env = e.serve_kat(key_file(state), port, window, "off")
        cmd = [*cmd, *KAT_SERVER_ARGS]
    else:
        cmd, env = e.serve_30b(key_file(state), port, window)
    return [sys.executable, str(ROOT / "tools/measuring_lock.py"), "run", "--", *cmd], env


def appended_prompt(e: Any, model: str) -> str:
    """The text the measured rows append to the system prompt: the harness's own, read off its client command."""
    if model != "kat":
        return e.TERSE
    row = e.claude_cmd("claude", "", Path(os.devnull), e.parse_variant(KAT_VARIANT))
    return row[row.index("--append-system-prompt") + 1]


def client(e: Any, state: Path, port: int, window: int, args: list[str],
           model: str = "30b") -> tuple[list[str], dict[str, str]]:
    env = e.client_env(port, key_file(state).read_text().strip(), window)
    if "CLAUDE_CODE_MAX_CONTEXT_TOKENS" not in env:  # N5 G408: under the bound a summary would not fit below its trigger
        print(f"claude_code: a {window}-token window is too small for Claude Code to compact before it fills; the "
              "server's 'prompt is too long' refusal is the only compaction", file=sys.stderr)
    # N5 G384: the Bash tool's grep prints files in a varying order; the harness's fix is a zsh trap. Under bash the
    # order varies too and BASH_ENV does not reach the tool's shell [measured, G402], so the tool is given zsh.
    zsh = shutil.which("zsh")
    if not zsh:
        raise SystemExit("claude_code: zsh is needed: the Bash tool's grep lists files in a varying order without "
                         "its trap (N5 G384)")
    (state / "zsh").mkdir(parents=True, exist_ok=True)
    (state / "zsh/.zshenv").write_text(e.ZSHENV)
    env.update(SHELL=zsh, ZDOTDIR=str(state / "zsh"))
    # N5 G412: an interactive session's side generations, off (the -p rows never send them, so the rows stay valid):
    # the recap after 3 minutes away (traced: one request, gone with the switch: cc_trace r_on / r_off), the prompt
    # suggestion and the terminal title
    env.update(CLAUDE_CODE_ENABLE_AWAY_SUMMARY="0", CLAUDE_CODE_ENABLE_PROMPT_SUGGESTION="false",
               CLAUDE_CODE_DISABLE_TERMINAL_TITLE="1")
    return ["claude", *e.CLIENT_FLAGS, "--append-system-prompt", appended_prompt(e, model), *args], env


def version_notice(e: Any, version_out: str) -> str:
    """N5 G408: the compaction settings are the traced client's behaviour, not documented: another version is said."""
    m = re.match(r"\s*(\d+\.\d+\.\d+)", version_out)
    if m and m[1] == e.TRACED_CLIENT:
        return ""
    return (f"claude_code: Claude Code {m[1] if m else '(version unknown)'} is installed; the window and compaction "
            f"settings were traced on {e.TRACED_CLIENT} (re-trace with tools/cc_trace.py)")


def inherited() -> dict[str, str]:
    """The caller's environment without what would redirect the client or change the engine's numerics."""
    # the window settings too: client_env omits CLAUDE_CODE_MAX_CONTEXT_TOKENS under its bound, and an inherited value
    # would put it back (Codex, N5 G408)
    drop = ("CLAUDE_CODE_MAX_CONTEXT_TOKENS", "CLAUDE_CODE_AUTO_COMPACT_WINDOW", "CLAUDE_AUTOCOMPACT_PCT_OVERRIDE",
            "CLAUDE_CODE_FILE_READ_MAX_OUTPUT_TOKENS", "BASH_MAX_OUTPUT_LENGTH")
    return {k: v for k, v in os.environ.items() if not k.startswith(("CARTHAGE_", "ANTHROPIC_")) and k not in drop}


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--model", choices=["30b", "kat"], default="30b",
                    help="30b: Qwen3-Coder-30B-A3B (default); kat: KAT-Coder-V2.5-Dev")
    ap.add_argument("--window", type=int, default=None, help="context window in tokens (default: the measured one)")
    ap.add_argument("--dry-run", action="store_true", help="print the command and its environment, start nothing")
    ap.add_argument("mode", choices=["serve", "run", "env"])
    ap.add_argument("rest", nargs=argparse.REMAINDER, help="after run / env: arguments for claude, untouched")
    a = ap.parse_args()
    rest = a.rest
    e = harness()
    window = a.window or (e.MAX_LEN_KAT if a.model == "kat" else e.MAX_LEN_30B)
    state = state_dir()
    cmd, env = serve(e, state, a.port, window, a.model) if a.mode == "serve" else \
        client(e, state, a.port, window, rest, a.model)
    if a.mode == "serve" and rest:
        ap.error(f"unknown arguments: {rest}")
    if a.dry_run or a.mode == "env":
        shown = {k: ("<the key in " + str(state / "key") + ">" if k == "ANTHROPIC_AUTH_TOKEN" else v) for k, v in env.items()}
        sys.stdout.write("".join(f"export {k}={shlex.quote(v)}\n" for k, v in shown.items()) + shlex.join(cmd) + "\n")
        return
    if a.mode == "run":
        try:
            out = subprocess.run(["claude", "--version"], capture_output=True, text=True, timeout=60).stdout
        except (OSError, subprocess.TimeoutExpired):
            out = ""
        if note := version_notice(e, out):
            print(note, file=sys.stderr)
    os.execvpe(cmd[0], cmd, {**inherited(), **env})


if __name__ == "__main__":
    main()

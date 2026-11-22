#!/usr/bin/env python3
"""E2E-1 (research/n5/results/claude_backend/design.md section 4): Claude Code (`claude -p`) driving
build/carthage-server's native POST /v1/messages on a 5-task script in a throwaway git repo.

    python3 tools/measuring_lock.py run -- python3 research/n5/results/claude_backend/e2e1/e2e1.py run \
        --engine 7b|30b|kat --work DIR --out research/n5/results/claude_backend/e2e1/run_7b.json
    python3 .../e2e1.py run --engine fake --work DIR --out OUT.json     # the dry run: --fake-engine, no GPU

Layout: claude -> a recording proxy (127.0.0.1) -> carthage-server (127.0.0.1). The proxy relays the bytes verbatim,
timestamps each SSE event, and reads the server's /metrics before and after every /v1/messages request (the requests
of `claude -p` are serial), so each turn gets [measured]:
- TTFT: message_start's arrival - the request (message_start goes out with the first token: native/server_main.cpp
  messages_reply), and the server's own TTFT (the carthage_ttft_seconds_sum delta);
- decode tok/s: (output_tokens - 1) / (message_delta - message_start);
- the usage split and the getter check (FIXES G302): message_start's cache_read_input_tokens == the request's
  carthage_prompt_reused_tokens_total delta, and input_tokens + cache_read == the carthage_prompt_tokens_total delta;
- tool_use blocks, carthage_tool_call_rejected_total{reason} deltas, the tool_results the next request carries.

Isolation (hard rules of the E2E-1 brief): claude gets a minimal environment (no inherited ANTHROPIC_* or user
variables), a throwaway HOME and CLAUDE_CONFIG_DIR, ANTHROPIC_BASE_URL = the loopback proxy, a dummy key equal to the
server's, CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1, DISABLE_TELEMETRY=1, --bare; it runs under `strace -f -e
trace=connect` and the run stops at the first connect to a non-loopback inet address (connects_outside_loopback).
Results are scrubbed of the work directory, the repo root and the home directory before they are written; the raw
logs (request bodies, server stderr, strace) stay in the work directory.
"""
from __future__ import annotations

import argparse
import contextlib
import functools
import hashlib
import http.client
import importlib.metadata
import importlib.util
import json
import math
import os
import re
import shutil
import signal
import socket
import stat
import subprocess
import tempfile
import sys
import threading
import time
import types
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from collections.abc import Callable, Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[5]
# E2E1_SERVER / E2E1_TOKDIR: another build or tokenizer directory (N5 G568: a git worktree has neither build/ nor
# models/, so its fake-engine dry run names the main checkout's)
SERVER = Path(os.environ.get("E2E1_SERVER") or ROOT / "build/carthage-server")
# the Qwen2.5 tokenizer and chat template (shared by the 7B)
TOKDIR = Path(os.environ.get("E2E1_TOKDIR") or ROOT / "models/hf/Qwen2.5-1.5B-Instruct")
CBIN = ROOT / "models/cbin/qwen2.5-7b-bpts-gptq-had-ao-mse-gh.cbin"
ROPE10240 = ROOT / "models/cbin/qwen2.5-7b-bpts-gptq-had-ao-mse-gh.rope10240.bin"
KEY = "e2e1-dummy-loopback-key"  # not a secret: the loopback server's own dummy key
ALIAS = "carthage"  # the model name every row serves and the client sends; not claude-: with a claude- name the client
# ignores CLAUDE_CODE_MAX_CONTEXT_TOKENS (N5 G408, results/claude_backend/cc_trace)
MODEL_ID = "qwen2.5-7b-bpts"
MAX_LEN_7B = 10240  # fp16 KV, LO 0: 3,564 MiB predicted + 16 reserve <= the 3,600 cap (tools/vram_model_bpts.py)
# the 30B MoE (N5 G355): fp16 KV at 8,192; the server fits the expert cache under its cap at load (G360), no knob here
TOKDIR_30B = Path("/models/carthage-archive/models/Qwen3-Coder-30B-A3B-Instruct")
CBIN_30B = Path("/models/carthage-archive/models/cbin/qwen3-coder-30b-a3b-w4g128.cbin")
# G378 e: 24,576 is the longest window the KV / expert-cache slab holds (92 blocks left at a full window, 1,015 at
# 1,024 positions against 1,021 at --max-len 8192; queue n32y [measured]); the elastic KV (G380 b) takes only the
# positions a conversation uses. Past the cbin's 8,192 stored RoPE rows the engine reads tools/rope_extend.py's sidecar.
MAX_LEN_30B = int(os.environ.get("E2E1_MAX_LEN_30B", "24576"))
ROPE_30B = CBIN_30B.with_suffix(".rope32768.bin")
MAX_LEN_LLAMA30B = int(os.environ.get("E2E1_MAX_LEN_LLAMA30B", "8192"))  # the reference rows' window (queue n32j on)
# KAT-Coder-V2.5-Dev on carthage-server (N5 G621 a): the stage 3 tokenizer and template directory (G520), the converted
# file, and KAT's measured window (stage 7 preflight, research/n5/results/n35/e2e_preflight). RoPE comes from the
# model's config: no sidecar. The server's elastic KV and expert-cache fit hold the window (G621 b fixes the fit).
TOKDIR_KAT = Path(os.environ.get("E2E1_KAT_DIR", "/models/carthage-archive/models/KAT-Coder-V2.5-Dev"))
CBIN_KAT = Path(os.environ.get("E2E1_KAT_CBIN", "/models/carthage-archive/cbin-kat-dev/kat-dev-g64s.cbin"))
MAX_LEN_KAT = int(os.environ.get("E2E1_MAX_LEN_KAT", "32768"))
MODEL_ID_KAT = "kat-coder-v2.5-dev"
# the environment a KAT server needs, set by name: every inherited CARTHAGE_* knob is dropped (start_server), these
# are the only ones a KAT row passes (CARTHAGE_Q35_LAYOUT=1: the qwen3_5_moe layout of the converted file)
KAT_ENV = {"CARTHAGE_Q35_LAYOUT": "1", "VRAM_KILL_MB": "3600"}
# N5 G621 c: 'off' passes the server's --thinking off (the llama.cpp reference rows ran with thinking off: --chat-
# template-kwargs enable_thinking false); 'client' passes nothing, and the server follows the request's thinking field
THINKING = ("off", "client")
# the reference runtime on the same model (G368 (1): model versus engine): llama.cpp's server, its own /v1/messages
# E2E1_LLAMA_SERVER: another build (N5 G443: 5a4afd8 for the qwen3_5_moe family, in its own prefix; the default stays
# the reference rows' 98e57ca); E2E1_LLAMA_ARGS: extra server arguments, split on spaces (e.g. --n-cpu-moe N)
LLAMA_SERVER = Path(os.environ.get("E2E1_LLAMA_SERVER", "/usr/local/bin/llama-server"))
LLAMA_ARGS = os.environ.get("E2E1_LLAMA_ARGS", "").split()
GGUF_30B = Path(os.environ.get("E2E1_GGUF", "/models/carthage-archive/gguf/qwen3-coder-30b/"
                                           "Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf"))
LLAMA_NGL = os.environ.get("E2E1_LLAMA_NGL", "0")  # layers on the GPU: the reference's answers, not its speed
MAX_TOKENS_CAP = 4096
TASK_TIMEOUT_S = 600
E2E2_TASK_TIMEOUT_S = 300  # E2E-2: one small task; E2E-1's five took 25 s each on the 30B
HIDDEN_TIMEOUT_S = 120
SERVER_STOP_S = 30.0  # [estimate] a server's grace after SIGTERM before SIGKILL: its device memory is freed at exit
HIDDEN_TIMED_OUT = "hidden tests: no result within"  # how check_hidden says its run timed out
RUN_BUDGET_S = 3600
SNIP = 300
SUBS: list[tuple[str, str]] = []  # local path -> placeholder, applied by snippet() before it truncates (set by main)

# ---------------------------------------------------------------- the task script

CALC = '''"""A tiny calculator used by the E2E-1 tasks."""

GREETING = "hello"
MAGIC_NUMBER = 4817


def add(a, b):
    return a + b


def sub(a, b):
    return a - b


def mul(a, b):
    return a + b


def greet(name):
    return f"{GREETING}, {name}!"
'''
TESTS = '''import unittest

import calc


class CalcTest(unittest.TestCase):
    def test_add(self):
        self.assertEqual(calc.add(2, 3), 5)

    def test_sub(self):
        self.assertEqual(calc.sub(7, 4), 3)

    def test_mul(self):
        self.assertEqual(calc.mul(3, 4), 12)

    def test_greet(self):
        self.assertTrue(calc.greet("Ada").endswith(", Ada!"))


if __name__ == "__main__":
    unittest.main()
'''
FILES = {
    "README.md": "# calc\n\nA tiny calculator. Run the tests with `python3 -m unittest`.\n",
    "calc.py": CALC,
    "test_calc.py": TESTS,
    "notes.txt": "Remember: MAGIC_NUMBER is documented in calc.py only.\n",
}
CALC_EDITED = CALC.replace('GREETING = "hello"', 'GREETING = "bonjour"')
TASKS = [
    ("list", "List the files in the current directory."),
    ("read", "Read calc.py and tell me the value of MAGIC_NUMBER. Reply with the number only."),
    ("edit", 'In calc.py, change the value of GREETING from "hello" to "bonjour". Change nothing else.'),
    ("test", "Run the tests with `python3 -m unittest` and tell me how many tests failed. Do not modify any file."),
    ("fix", "The test test_mul fails. Fix the bug in calc.py so that all tests pass. Do not edit test_calc.py."),
]
# Bash commands claude may run without a prompt (anything else is denied in -p mode and counted as a denial)
ALLOWED = ["Read", "Edit", "Bash(ls:*)", "Bash(cat:*)", "Bash(head:*)", "Bash(find:*)", "Bash(grep:*)", "Bash(tree:*)",
           "Bash(git status:*)", "Bash(git diff:*)", "Bash(git ls-files:*)", "Bash(python3 -m unittest:*)",
           "Bash(python -m unittest:*)", "Bash(pytest:*)", "Bash(python3 -m pytest:*)", "Bash(python -m pytest:*)"]
# N5 G635: read-only git with -C on the work directory. The client's own read-only check already runs plain git log,
# show, diff, status, blame and rev-parse (and refuses their writing flags), never one that starts `git -C <dir>`:
# stage 7 lost two rows to a denied history search. A rule is a prefix, so it would also pass a writing flag after the
# subcommand: DENIED refuses those (--output writes a file; a deny rule wins over every allow rule). Every other git
# subcommand stays denied. A shell redirection after an allowed command (`git show ... > file`) is not refused here:
# the agent already has Write and Edit inside its box, so overwriting a file there is no escalation (coordinator on
# Codex's finding 5, 2026-11-19).
GIT_READ = ("log", "show", "diff", "status", "blame", "rev-parse")
DENIED = ["Bash(git *--output*)", "Bash(git *--ext-diff*)", "Bash(git *--textconv*)", "Bash(git -c *)"]


def git_read_rules(short: bool) -> list[str]:
    """The -C forms of the read-only git subcommands, on the directories the agent starts in: '.', and SHORT inside
    the box of the 'short' variant (the long work directory of a plain run differs per task: no rule names it)."""
    return [f"Bash(git -C {d} {sub}:*)" for d in (".", *([SHORT] if short else [])) for sub in GIT_READ]


REPO_TIME = 1767268800  # 2026-01-01 12:00:00 UTC
REPO_DATE = f"{REPO_TIME} +0000"


def make_repo(repo: Path, files: dict[str, str] | None = None) -> None:
    """The throwaway project, one commit. E2E-1's: four files, test_mul fails (mul adds)."""
    files = FILES if files is None else files
    for name in files:  # Codex round 6: a name is a relative path inside the repository, checked before anything
        if not name or Path(name).is_absolute() or ".." in Path(name).parts or not Path(name).parts:
            raise ValueError(f"task file name {name!r}: not a relative path inside the repository")
    repo.mkdir(parents=True)
    for name, text in files.items():
        (repo / name).parent.mkdir(parents=True, exist_ok=True)  # a task's file may sit in a directory (tests/)
        (repo / name).write_text(text)
    git = ["git", "-c", "user.name=e2e1", "-c", "user.email=e2e1@example.invalid", "-c", "commit.gpgsign=false"]
    # N5 G700 (b), (c): one fixed time for the commit and for every path, so the commit hash and what `ls -l`, `stat`
    # and `git log` print are the same in every run of a task (they are tool results, so part of the next prompt)
    env = {**os.environ, "GIT_AUTHOR_DATE": REPO_DATE, "GIT_COMMITTER_DATE": REPO_DATE}
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=repo, check=True)
    subprocess.run([*git, "add", "."], cwd=repo, check=True)
    subprocess.run([*git, "commit", "-q", "-m", "init"], cwd=repo, check=True, env=env)
    for path in [repo, *repo.rglob("*")]:
        if ".git" not in path.relative_to(repo).parts[:-1]:  # .git itself too: `ls -la` lists it (any later git command that locks the index moves it again, G705)
            os.utime(path, (REPO_TIME, REPO_TIME), follow_symlinks=False)


def unittest_rc(repo: Path) -> int:
    """The suite's exit code on the files as they are: no cached bytecode (an edit of the same size within the same
    second as a cached .pyc would otherwise run the stale code)."""
    shutil.rmtree(repo / "__pycache__", ignore_errors=True)
    return subprocess.run([sys.executable, "-I", "-B", "-m", "unittest", "-q"], cwd=repo, capture_output=True,
                          timeout=60).returncode


def check_task(name: str, repo: Path, result_text: str, tool_uses: list[dict]) -> tuple[bool, str]:
    """Mechanical success of one task (file content, a test exit code, or the answer's text)."""
    calc, tests = (repo / "calc.py").read_text(), (repo / "test_calc.py").read_text()
    if name == "list":
        missing = [f for f in FILES if f not in result_text]
        return not missing, f"missing from the answer: {missing}" if missing else "all four files named"
    if name == "read":
        return "4817" in result_text, "4817 in the answer" if "4817" in result_text else "4817 not in the answer"
    if name == "edit":
        return calc == CALC_EDITED, "calc.py == the exact edit" if calc == CALC_EDITED else "calc.py differs from the exact edit"
    if name == "test":
        ran = any(u["name"] == "Bash" and "unittest" in str(u["input"].get("command", "")) for u in tool_uses)
        said = re.search(r"\b(1|one)\b", result_text, re.I) is not None
        same = calc == CALC_EDITED and tests == TESTS
        return ran and said and same, f"ran unittest {ran}, answer says 1 {said}, files unchanged {same}"
    if name == "fix":
        rc = unittest_rc(repo)
        return rc == 0 and tests == TESTS, f"unittest rc {rc}, test_calc.py unchanged {tests == TESTS}"
    raise ValueError(name)


# ---------------------------------------------------------------- pure parsers (unit-tested)

class SSEParser:
    """Incremental SSE frames from a raw HTTP response: (seconds, event, data dict) per frame."""

    def __init__(self) -> None:
        self.buf, self.head_done, self.status, self.frames = b"", False, 0, []
        self.body = b""

    def feed(self, chunk: bytes, t: float) -> None:
        self.buf += chunk
        if not self.head_done:
            i = self.buf.find(b"\r\n\r\n")
            if i < 0:
                return
            head, self.buf = self.buf[:i].decode("latin-1"), self.buf[i + 4:]
            self.status, self.head_done = int(head.split(" ", 2)[1]), True
        self.body += self.buf
        while True:
            i = self.buf.find(b"\n\n")
            if i < 0:
                break
            frame, self.buf = self.buf[:i].decode("utf-8", "replace"), self.buf[i + 2:]
            ev, data = "", ""
            for line in frame.split("\n"):
                if line.startswith("event:"):
                    ev = line[6:].strip()
                elif line.startswith("data:"):
                    data += line[5:].strip()
            try:
                self.frames.append((t, ev, json.loads(data) if data else {}))
            except ValueError:
                self.frames.append((t, ev, {"unparsed": data}))


METRIC = re.compile(r'^(carthage_[a-z_]+)(?:\{([^}]*)\})?\s+(\S+)$')


def parse_metrics(text: str) -> dict[str, float]:
    """The counters E2E-1 reads, flat: name or name{labels} -> value."""
    out = {}
    for line in text.splitlines():
        m = METRIC.match(line.strip())
        if m:
            out[m[1] + (f"{{{m[2]}}}" if m[2] else "")] = float(m[3])
    return out


def metrics_delta(a: dict[str, float], b: dict[str, float]) -> dict[str, float]:
    return {k: b[k] - a.get(k, 0.0) for k in b if b[k] - a.get(k, 0.0) != 0}


def end_counters(m: dict[str, float]) -> dict[str, int]:
    """The run file's end-of-run totals (N5 G763): the server's own counters, histograms' buckets left out."""
    return {k: int(v) for k, v in m.items() if k.startswith("carthage_") and k.split("{")[0].endswith("_total")}


def lookup_of(delta: dict[str, float]) -> list[list[int]]:
    """The turn's lookup verify passes as [drafted, accepted, count] (N5 G374)."""
    pat = r'carthage_lookup_passes_total\{drafted="(\d+)",accepted="(\d+)"\}'
    return sorted([int(m[1]), int(m[2]), int(v)] for k, v in delta.items() if (m := re.match(pat, k)))


def rejected_of(delta: dict[str, float]) -> dict[str, int]:
    out = {}
    for k, v in delta.items():
        m = re.match(r'carthage_tool_call_rejected_total\{reason="([^"]+)"\}', k)
        if m:
            out[m[1]] = int(v)
    return out


def canon_sha256(obj: Any) -> str:
    """sha256 of an object's canonical JSON: equal exactly for equal content, whatever its size."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def turn_record(t_req: float, status: int, frames: list, delta: dict[str, float], body: dict | None) -> dict:
    """One /v1/messages turn from its timed SSE frames and the server's metric deltas."""
    rec: dict[str, Any] = {"http_status": status}
    if isinstance(body, dict):
        msgs = body.get("messages") or []
        last = msgs[-1] if msgs else {}
        results = [b for b in (last.get("content") or []) if isinstance(b, dict) and b.get("type") == "tool_result"] \
            if isinstance(last.get("content"), list) else []
        rec["request"] = {"messages": len(msgs), "max_tokens": body.get("max_tokens"), "model": body.get("model"),
                          "tools": [t.get("name") for t in body.get("tools") or []],
                          "tool_results": [{"is_error": bool(r.get("is_error")), "id": r.get("tool_use_id"),
                                            "sha256": canon_sha256(r.get("content")),  # of the whole result (G705)
                                            "content": snippet(r.get("content"))} for r in results],
                          # what the model is asked: two requests are equal exactly when these are (G705)
                          "sha256": canon_sha256({k: body.get(k) for k in ("system", "messages", "tools")})}
    start = next(((t, d) for t, e, d in frames if e == "message_start"), None)
    mdelta = next(((t, d) for t, e, d in frames if e == "message_delta"), None)
    blocks: dict[int, dict] = {}
    for _, e, d in frames:
        if e == "content_block_start":
            blocks[d["index"]] = dict(d["content_block"], json="")
        elif e == "content_block_delta":
            b, dl = blocks.setdefault(d["index"], {"type": "?"}), d["delta"]
            if dl.get("type") == "text_delta":
                b["text"] = b.get("text", "") + dl["text"]
            elif dl.get("type") == "input_json_delta":
                b["json"] = b.get("json", "") + dl["partial_json"]
    rec["tool_uses"] = []
    text = ""
    for i in sorted(blocks):
        b = blocks[i]
        if b.get("type") == "tool_use":
            try:
                inp = json.loads(b["json"]) if b.get("json") else {}
            except ValueError:
                inp = {"unparsed": b["json"]}
            rec["tool_uses"].append({"name": b.get("name"), "input": inp})
        elif b.get("type") == "text":
            text += b.get("text", "")
    rec["text"] = snippet(text)
    rec["text_sha256"] = hashlib.sha256(text.encode()).hexdigest()  # the snippet is cut: rows compare by this
    rec["errors"] = [d for _, e, d in frames if e == "error"]
    reused_d = delta.get("carthage_prompt_reused_tokens_total")
    prompt_d = delta.get("carthage_prompt_tokens_total", 0.0)
    rec["prompt_tokens"] = int(prompt_d)
    usage = (start[1].get("message", {}).get("usage") or {}) if start else {}
    if "carthage_prompt_tokens_total" not in delta and usage:
        # N5 G567: a server without the carthage_* counters (llama.cpp) states the prompt in message_start's usage only
        rec["prompt_tokens"] = int(usage.get("input_tokens") or 0) + int(usage.get("cache_read_input_tokens") or 0)
        rec["prompt_tokens_source"] = "message_start usage"
    rec["reused_metric_delta"] = int(reused_d or 0)
    rec["rejected"] = rejected_of(delta)
    if lookup_of(delta):
        rec["lookup_passes"] = lookup_of(delta)
    ttft_n = delta.get("carthage_ttft_seconds_count", 0.0)
    rec["ttft_server_s"] = round(delta.get("carthage_ttft_seconds_sum", 0.0) / ttft_n, 3) if ttft_n else None
    if start:
        u = start[1].get("message", {}).get("usage", {})
        rec["usage_start"] = u
        rec["ttft_client_s"] = round(start[0] - t_req, 3)
        cache = u.get("cache_read_input_tokens")
        # the getter check (FIXES G302): message_start's split == the server's per-request reuse and prompt counters
        rec["getter_ok"] = (cache == (reused_d or 0) and u.get("input_tokens", 0) + (cache or 0) == int(prompt_d))
    else:
        rec["usage_start"], rec["ttft_client_s"], rec["getter_ok"] = None, None, None
    if mdelta:
        out = mdelta[1].get("usage", {}).get("output_tokens", 0)
        rec["output_tokens"], rec["stop_reason"] = out, mdelta[1].get("delta", {}).get("stop_reason")
        rec["message_delta_usage_keys"] = sorted(mdelta[1].get("usage", {}))
        dt = mdelta[0] - start[0] if start else 0
        rec["decode_tok_s"] = round((out - 1) / dt, 2) if out > 1 and dt > 0 else None
        rec["wall_s"] = round(mdelta[0] - t_req, 3)
    else:
        rec["output_tokens"], rec["stop_reason"], rec["decode_tok_s"], rec["wall_s"] = None, None, None, None
    return rec


def snippet(x: Any) -> str:
    """At most SNIP characters, scrubbed first (a cut path would no longer match its placeholder)."""
    if isinstance(x, list):
        x = "".join(b.get("text", "") for b in x if isinstance(b, dict))
    s = scrub(x if isinstance(x, str) else json.dumps(x), SUBS)
    return s if len(s) <= SNIP else s[:SNIP] + f"...(+{len(s) - SNIP} chars)"


CONNECT = re.compile(r'connect\(\d+, \{sa_family=(AF_INET6?),.*?(?:inet_addr\("([^"]+)"\)|inet_pton\(AF_INET6, "([^"]+)")')


def connects_outside_loopback(strace_text: str) -> list[str]:
    """Every inet connect in an `strace -e trace=connect` log whose address is not loopback (AF_UNIX is local)."""
    bad = []
    for line in strace_text.splitlines():
        m = CONNECT.search(line)
        if not m:
            continue
        addr = m[2] or m[3] or ""
        if not (addr.startswith("127.") or addr in ("::1", "::ffff:127.0.0.1")):
            bad.append(line.strip())
    return bad


def scrub(obj: Any, subs: list[tuple[str, str]]) -> Any:
    """Replace the local paths (longest first) in every string of a JSON value."""
    if isinstance(obj, str):
        for a, b in subs:
            obj = obj.replace(a, b)
        return obj
    if isinstance(obj, list):
        return [scrub(x, subs) for x in obj]
    if isinstance(obj, dict):
        return {k: scrub(v, subs) for k, v in obj.items()}
    return obj


def leak_needles(work: Path) -> list[str]:
    """What a written record must not contain: the home, the user's name and the scratch directory above `work`."""
    return [str(Path.home()), Path.home().name, os.environ.get("USER", ""), str(work.parent)]


def path_subs(work: Path) -> list[tuple[str, str]]:
    """Local path -> placeholder, longest first. Every leak needle has one: a record that only names the directory
    above `work` (a command that lists it) was refused at the end of a finished row and lost (G743)."""
    subs = {str(work): "<work>", str(work.parent): "<scratch>", str(ROOT): "<repo-root>", str(Path.home()): "<home>",
            Path.home().name: "<user>", os.environ.get("USER", ""): "<user>"}
    return sorted(((a, b) for a, b in subs.items() if a), key=lambda x: -len(x[0]))


def leaks(text: str, needles: list[str]) -> list[str]:
    return [n for n in needles if n and n in text]


def summarize(task: dict) -> dict:
    """The per-task row: turns, tool calls, rejections, TTFT / tok/s per turn, reuse, the getter check."""
    turns = task["turns"]
    return {
        "task": task["name"], "success": task["success"], "why": task["why"], "timeout": task["timeout"],
        "wall_s": task["wall_s"], "turns": len(turns), "claude_num_turns": task.get("claude", {}).get("num_turns"),
        "tool_calls": sum(len(t["tool_uses"]) for t in turns),
        "tool_names": [u["name"] for t in turns for u in t["tool_uses"]],
        "rejected": {k: sum(t["rejected"].get(k, 0) for t in turns) for t in turns for k in t["rejected"]},
        "tool_results_is_error": sum(r["is_error"] for t in turns for r in t.get("request", {}).get("tool_results", [])),
        "permission_denials": len(task.get("claude", {}).get("permission_denials") or []),
        "ttft_client_s": [t["ttft_client_s"] for t in turns], "ttft_server_s": [t["ttft_server_s"] for t in turns],
        "decode_tok_s": [t["decode_tok_s"] for t in turns], "prompt_tokens": [t["prompt_tokens"] for t in turns],
        "cache_read": [(t["usage_start"] or {}).get("cache_read_input_tokens") for t in turns],
        "output_tokens": [t["output_tokens"] for t in turns], "stop_reasons": [t["stop_reason"] for t in turns],
        "getter_ok": all(t["getter_ok"] for t in turns if t["getter_ok"] is not None) if turns else None,
    }


# ---------------------------------------------------------------- E2E-2: hidden tests (N5 G371)
def beside(name: str) -> Any:
    """A module beside this file, loaded by path: this script is not in a package."""
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def e2e2_tasks() -> Any:
    """The E2E-2 task set (e2e2_tasks.py)."""
    return beside("e2e2_tasks")


# The held-out set (research/n5/results/n37/heldout/README.md): the Python exercises of the Aider Polyglot benchmark in
# E2E-2's shape, run for confirmation only. A JSON file read as data (its content came from outside: nothing of it is
# imported), refused unless its tasks give HELDOUT_SHA256, the digest it was frozen at, kept here in the code (Codex:
# a digest inside the file it protects vouches for nothing) and taken over every field the harness uses.
HELDOUT_TASKS = ROOT / "research/n5/results/n37/heldout/heldout_tasks.json"
HELDOUT_FIELDS = ("name", "prompt", "files", "hidden", "solution", "editable")
HELDOUT_SHA256 = "d168388cccb9c65f3e50543303135a1c2a68b73679be46aae3db7cfd4486e111"


def heldout_sha256(tasks: list[dict], fields: tuple[str, ...] = HELDOUT_FIELDS) -> str:
    """The held-out set's digest: every HELDOUT_FIELDS field of every task, in order (fields: another set's)."""
    return hashlib.sha256(json.dumps([{k: t[k] for k in fields} for t in tasks],
                                     sort_keys=True).encode()).hexdigest()


def heldout_tasks() -> Any:
    """The held-out task set, with the names a task set module gives (TASKS, SUITE_SHA256, CONTINUITY)."""
    data = json.loads(HELDOUT_TASKS.read_text())
    tasks = data["tasks"]
    for t in tasks:
        missing = [k for k in HELDOUT_FIELDS if k not in t]
        if missing:
            raise SystemExit(f"{HELDOUT_TASKS.name}: task {t.get('name')!r} has no {', '.join(missing)}")
        extra = sorted(set(t) - set(HELDOUT_FIELDS))  # Codex on the merge: a field the digest does not cover
        if extra:
            raise SystemExit(f"{HELDOUT_TASKS.name}: task {t.get('name')!r} has fields outside the frozen ones: "
                             f"{', '.join(extra)}")
    sha = heldout_sha256(tasks)
    if sha != HELDOUT_SHA256:
        raise SystemExit(f"{HELDOUT_TASKS.name}: not the frozen set (its tasks hash to {sha}, frozen at "
                         f"{HELDOUT_SHA256})")
    return types.SimpleNamespace(TASKS=tasks, SUITE_SHA256=sha, CONTINUITY=(), __file__=str(HELDOUT_TASKS))


# The second development set (N5 G744 b, research/n5/results/n37/devset2/README.md): public tasks in other languages,
# for development (transcripts may be read, rules may be diagnosed on it). A task has the held-out fields plus `lang`
# and `check`: the key of the RUNNERS entry that runs its hidden tests (lang_runners.py; a name, never a command).
# Data from outside, pinned the same way: by DEVSET2_SHA256 here, over every field.
DEVSET2_TASKS = ROOT / "research/n5/results/n37/devset2/devset2_tasks.json"
DEVSET2_FIELDS = (*HELDOUT_FIELDS, "lang", "check")
DEVSET2_SHA256 = "fe523fd8ae6de0fa4933f3ebf0353ce6a0b2da387a66c4ef424aa66922a6fac0"
LANG = beside("lang_runners")
RUNNERS = LANG.RUNNERS
# Version 2 (N5 G751 a): the offline dependency directory of the runners that need one (jest and babel, Gradle and
# the JUnit / AssertJ jars, the vendored crates), prepared once by devset2/prepare_deps.py and never fetched by a
# run. Downloaded code: it is only ever read inside a box, bound read-only at LANG.DEPS_AT. Pinned by
# DEVSET2_DEPS_SHA256, over every file of the parts the runners name (LANG.DEPS); the `cache` directory beside them
# (warm_cache) is the harness's own build output and is not part of the digest.
DEVSET2_DEPS = Path(os.environ.get("CARTHAGE_DEVSET2_DEPS", "/models/carthage-archive/devset2_deps"))
DEVSET2_DEPS_SHA256 = "25e4fb1c1423d53b9f6cd4165ad936fc0903da411acbd01ecfc56d9e4d49c221"
TASK_AT = "/tmp/task"  # a scored copy is at TASK_AT/<task name> in its box (a C++ exercise is named by its directory)


def tree_sha256(root: Path) -> str:
    """The digest of a directory: every entry's path, kind, executable bit and bytes (a link: its target), sorted."""
    h = hashlib.sha256()
    for here, dirs, files in os.walk(root):
        dirs.sort()
        for name in sorted([*dirs, *files]):
            p = Path(here) / name
            rel, mode = p.relative_to(root).as_posix(), os.lstat(p).st_mode
            if stat.S_ISLNK(mode):
                h.update(f"L {rel} {os.readlink(p)}\n".encode())
            elif stat.S_ISDIR(mode):
                h.update(f"D {rel}\n".encode())
            else:
                h.update(f"F {rel} {int(bool(mode & 0o111))} {file_sha256(p)}\n".encode())
    return h.hexdigest()


def deps_sha256(root: Path) -> tuple[str, dict[str, str]]:
    """(the dependency directory's digest, the digest of each pinned part; a missing part is 'missing')."""
    parts = {d: tree_sha256(root / d) if (root / d).is_dir() else "missing" for d in LANG.DEPS}
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest(), parts


@functools.lru_cache(maxsize=None)
def devset2_deps() -> Path:
    """The offline dependency directory, checked once per process against its pin: a run with other packages than
    the validated ones is refused."""
    sha, parts = deps_sha256(DEVSET2_DEPS)
    if sha != DEVSET2_DEPS_SHA256:
        raise SystemExit(f"{DEVSET2_DEPS}: not the pinned dependency directory of the second development set (it "
                         f"hashes to {sha}, pinned at {DEVSET2_DEPS_SHA256}; parts: {parts}). Prepare it with "
                         "research/n5/results/n37/devset2/prepare_deps.py or point CARTHAGE_DEVSET2_DEPS at it")
    return DEVSET2_DEPS


def devset2_tasks() -> Any:
    """The second development set, loaded as data (never imported), with the names a task set module gives. A file
    that several tasks ship with the same bytes (C++: the test framework's header) is stored once, under `shared`;
    the digest is over the tasks with every file's text in place."""
    data = json.loads(DEVSET2_TASKS.read_text())
    tasks, shared = data["tasks"], data.get("shared", {})
    for t in tasks:
        if set(t) != set(DEVSET2_FIELDS):
            raise SystemExit(f"{DEVSET2_TASKS.name}: task {t.get('name')!r}: its fields are not exactly "
                             f"{', '.join(DEVSET2_FIELDS)}")
        if t["check"] not in RUNNERS or RUNNERS[t["check"]].lang != t["lang"]:
            raise SystemExit(f"{DEVSET2_TASKS.name}: task {t['name']!r}: no runner {t['check']!r} for {t['lang']!r}")
        if isinstance(t["files"], dict):
            t["files"] = {name: shared.get(text.get("shared"), text) if isinstance(text, dict) else text
                          for name, text in t["files"].items()}
    sha = heldout_sha256(tasks, DEVSET2_FIELDS)
    if sha != DEVSET2_SHA256:
        raise SystemExit(f"{DEVSET2_TASKS.name}: not the pinned set (its tasks hash to {sha}, pinned at "
                         f"{DEVSET2_SHA256})")
    return types.SimpleNamespace(TASKS=tasks, SUITE_SHA256=sha, CONTINUITY=(), __file__=str(DEVSET2_TASKS))


SUITES = {"e2e2": e2e2_tasks, "heldout": heldout_tasks, "devset2": devset2_tasks}  # the hidden-test suites of --suite


# The strict test run (Codex round 4), one rule for the hidden scorer and the search loop's shipped-test run: the
# exact test files given (argv[1], a JSON list of paths), each imported by name and nothing else of the tree (no
# discovery, which imports every package it walks and every test*.py module: a module that patches the code under
# test at import would rescue it), in a fresh interpreter started with -I -B (no user site, no PYTHON* variables, the
# working directory off the path until the line below puts the task's source first) and PYTHONNOUSERSITE /
# PYTHONDONTWRITEBYTECODE set (strict_env). The runner is unittest, the stdlib's: pytest (and with it conftest.py and
# ini files) is not on the box's interpreter, and planted() refuses the files a runner or the interpreter could load
# on its own. A module that fails to import is a failing test of that module, as discovery makes it. Runs in the
# task's repository; the last stdout line is "<nonce> <JSON {test id: [module, status]}>", the nonce read from stdin
# only after the run: code under test that ends the interpreter early (os._exit(0)) leaves no such line. This guards
# against accidents and against code that rescues itself at import, not against code written to forge unittest's
# result (a model that attacks its judge that way is outside this harness's scope: G371).
STRICT_RUNNER = r'''import hashlib, importlib.util, json, os, re, sys, unittest
sys.path.insert(0, ".")
loader, suite, out = unittest.defaultTestLoader, unittest.TestSuite(), {}
names, root = json.loads(sys.argv[1]), sys.argv[2]  # root: where the test files are (read-only in the box)
def digest(path):
    try:
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except OSError:
        return None
before = {name: digest(os.path.join(root, name)) for name in names}  # Codex round 8: checked again after the run
for name in names:
    module = name[:-3].replace("/", ".")
    try:  # the exact file, by path: a package or another module of that name cannot stand in for it (Codex round 5)
        spec = importlib.util.spec_from_file_location(module, os.path.join(root, name))
        mod = importlib.util.module_from_spec(spec)
        mod.__file__ = os.path.abspath(name)  # the test's place in the tree: a test that reads its directory sees it
        sys.modules[module] = mod
        spec.loader.exec_module(mod)
        suite.addTests(loader.loadTestsFromModule(mod))
    except Exception:  # SkipTest at import included: a failing test of that module, never a skip
        sys.modules.pop(module, None)
        suite.addTest(unittest.loader._make_failed_import_test(module, loader.suiteClass)[0])
def flat(s):
    for t in s:
        if isinstance(t, unittest.TestSuite):
            yield from flat(t)
        else:
            yield t
def module(t):
    if type(t).__name__ == "_FailedTest":
        return t._testMethodName
    if isinstance(t, unittest.TestCase):
        return type(t).__module__
    m = re.search(r"\(([\w.]+)\)", str(t))  # a setUpClass / setUpModule error: "setUpClass (module.Class)"
    return m.group(1).rsplit(".", 1)[0] if m and "." in m.group(1) else m.group(1) if m else "?"
def mark(t, status):
    out[t.id()] = [module(t), status]
tests = list(flat(suite))
r = unittest.TextTestRunner(stream=sys.stderr, verbosity=2).run(suite)
for t in tests:
    mark(t, "pass")
for t, _ in r.skipped:
    mark(t, "skip")
for t in [x for x, _ in r.failures] + list(r.unexpectedSuccesses):
    mark(t, "fail")
for t, _ in r.expectedFailures:
    mark(t, "xfail")
for t, _ in r.errors:
    mark(t, "error")
for name in names:  # a test file that changed while the tests ran: whatever they reported, the run is bad
    if digest(os.path.join(root, name)) != before[name]:
        out[name + " changed during the run"] = [name[:-3].replace("/", "."), "error"]
print(sys.stdin.readline().strip(), json.dumps(out), flush=True)
'''


def passed_status(status: str) -> bool:
    """A strict run's test status that counts as passed: 'pass' only. A skip, an expected failure, an unexpected
    success, a failure and an error are all not passed (Codex round 5: code that raises SkipTest is no pass)."""
    return status == "pass"
# files a test runner or the interpreter loads on its own (pytest's conftest.py, the site module's hooks and .pth
# files): a tree that adds one is refused, in the scorer and in the loop alike (planted)
HOOK_FILES = ("conftest.py", "sitecustomize.py", "usercustomize.py")


def strict_cmd(names: list[str], tests_root: str = ".") -> list[str]:
    """The strict test run of these test files (STRICT_RUNNER), to be started in the task's repository, boxed.
    tests_root: the directory that holds them (Codex round 8: a harness-owned one, bound read-only, outside the copy
    the code under test may write; "." only where nothing is at stake)."""
    return [sys.executable, "-I", "-B", "-c", STRICT_RUNNER, json.dumps(sorted(names)), tests_root]


STRICT_ENV = {"PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1"}


def strict_env() -> dict[str, str]:
    """The strict run's environment: the caller's, without PYTHON* variables, with STRICT_ENV (no user site, no
    bytecode)."""
    return {**{k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}, **STRICT_ENV}


def planted(repo: Path, files: Mapping[str, str]) -> list[str]:
    """The hook files (HOOK_FILES, *.pth) a tree has that the task did not ship, at any depth, sorted."""
    out = []
    for p in repo.rglob("*"):
        rel = p.relative_to(repo).as_posix()
        if {".git", "__pycache__"} & set(p.relative_to(repo).parts) or rel in files:
            continue
        if p.name in HOOK_FILES or p.name.endswith(".pth"):
            out.append(rel)
    return sorted(out)


IMPORT_ROOTS = (".",)  # the strict runner's import path entries inside the tree (STRICT_RUNNER puts "." first)


def shadows(repo: Path, names: Iterable[str]) -> list[str]:
    """Entries of a tree that resolve to the import name of a shipped module, in either direction (Codex rounds 5
    and 7): beside a shipped x.py, a directory x (a package or a namespace directory) or any x.* but x.py (x.pyc,
    x.so, x.*.so, a link); beside a shipped package x/, any x.*. Under every import root the runner uses. A bytecode
    cache (__pycache__) has no import name of its own and is left out of every copy that is run. names: the shipped
    files (the .py ones count). One rule for the scorer and the search loop, which refuse a tree that has one."""
    out, names_set = set(), {Path(n).as_posix() for n in names}
    for root in IMPORT_ROOTS:
        for name in sorted(names_set):
            rel = Path(name)
            if rel.suffix != ".py" or (root != "." and not rel.is_relative_to(root)):
                continue
            rel = rel if root == "." else rel.relative_to(root)
            package = rel.name == "__init__.py"
            if package and rel.parent == Path("."):
                continue  # an __init__.py at the root names no module
            where, stem = (rel.parent.parent, rel.parent.name) if package else (rel.parent, rel.stem)
            d = repo / root / where
            if d.is_symlink() or not d.is_dir():
                continue
            for p in d.iterdir():
                own = (package and p.name == stem and p.is_dir() and not p.is_symlink()) or \
                    (not package and p.name == rel.name)
                if not own and (p.name == stem or p.name.startswith(stem + ".")):
                    out.add((Path(root) / where / p.name).as_posix().removeprefix("./"))
            # Codex round 9: every package on the module's ancestor path is imported first, so a competitor there
            # (an unshipped __init__ of any form in an ancestor directory, a module or a link of the ancestor's
            # name beside it) could put anything in sys.modules under the shipped module's name
            for i in range(len(where.parts)):
                parent, anc = Path(*where.parts[:i]), where.parts[i]
                pd, ad = repo / root / parent, repo / root / parent / anc
                if pd.is_symlink() or not pd.is_dir():
                    break
                for p in pd.iterdir():
                    rel_p = (Path(root) / parent / p.name).as_posix().removeprefix("./")
                    if p.name.startswith(anc + ".") and rel_p not in names_set or (p.name == anc and p.is_symlink()):
                        out.add(rel_p)
                if ad.is_symlink() or not ad.is_dir():
                    break
                for p in ad.iterdir():
                    rel_p = (Path(root) / parent / anc / p.name).as_posix().removeprefix("./")
                    if (p.name == "__init__" or p.name.startswith("__init__.")) and rel_p not in names_set:
                        out.add(rel_p)
    return sorted(out)


def write_new(path: Path, data: bytes, root: Path) -> None:
    """A host-side write into a tree under root that never follows a link (Codex round 5): every component below root
    is checked with lstat and must be a real directory (missing ones are created), and the file is created anew with
    O_NOFOLLOW | O_EXCL."""
    rel = path.relative_to(root)
    d = root
    for part in rel.parts[:-1]:
        d = d / part
        if d.is_symlink() or (d.exists() and not d.is_dir()):
            raise ValueError(f"{rel}: {d.relative_to(root)} is not a real directory of the tree")
        d.mkdir(exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
    with os.fdopen(fd, "wb") as f:
        f.write(data)


def regular_copy(src: Path, dest: Path, drop: Callable[[str], bool] = lambda rel: False) -> None:
    """A fresh harness-owned copy of a tree's real directories and regular files only (no link, no device, no git
    data, no bytecode): what a host-side write may then go into (Codex round 5). drop(rel): entries left out."""
    dest.mkdir(parents=True)
    for here, dirs, files in os.walk(src, followlinks=False):
        base = Path(here).relative_to(src)
        keep = []
        for d in dirs:
            rel = (base / d).as_posix()
            if not os.path.islink(Path(here) / d) and d not in (".git", "__pycache__") and not drop(rel):
                keep.append(d)
                (dest / rel).mkdir()
        dirs[:] = keep
        for name in files:
            p, rel = Path(here) / name, (base / name).as_posix()
            if drop(rel) or not stat.S_ISREG(os.lstat(p).st_mode):
                continue
            fd = os.open(p, os.O_RDONLY | os.O_NOFOLLOW)
            with os.fdopen(fd, "rb") as f:
                write_new(dest / rel, f.read(), dest)
            os.chmod(dest / rel, stat.S_IMODE(os.lstat(p).st_mode))


def strict_results(stdout: str, nonce: str) -> dict[str, list[str]] | None:
    """The strict run's results from its output (None: it did not finish)."""
    last = (stdout.strip().splitlines() or [""])[-1]
    if not last.startswith(nonce + " "):
        return None
    try:
        out = json.loads(last[len(nonce) + 1:])
    except ValueError:
        return None
    return out if isinstance(out, dict) else None


# Replaced by empty mounts in every box: every top-level directory but the system's own (N5 G777: a build's leftover
# copy of the second development set, hidden tests and solutions in clear, lay under /models, and three tasks read
# it; a list of names to hide would miss the next such directory, so the list is of what stays).
SYSTEM_ROOTS = ("bin", "boot", "dev", "etc", "lib", "lib64", "proc", "sbin", "sys", "usr")
HIDDEN = (Path("/home"), Path("/run"), Path("/tmp"), Path("/var"),
          *sorted(p for p in Path("/").iterdir() if p.is_dir() and not p.is_symlink()
                  and p.name not in (*SYSTEM_ROOTS, "home", "run", "tmp", "var")))
# N5 G563: what no box may show, checked on every box's mount list: the task set (hidden tests and solutions in clear);
# a caller adds its own (the records, the scoring set). MOUNT_LOG: the mount list of every box built, for the record.
PROTECTED: list[Path] = [Path(__file__).resolve().with_name("e2e2_tasks.py"), HELDOUT_TASKS.resolve(),
                         DEVSET2_TASKS.resolve()]
MOUNT_LOG: list[list[list[str]]] = []
Binds = tuple[tuple[str, Path, str], ...] | list[tuple[str, Path, str]]


def mounts(rw: list[Path], ro: tuple[Path, ...] | list[Path] = (), at: Binds = ()) -> list[list[str]]:
    """A box's mount list over the hidden roots, in bind order: [mode ('ro' / 'rw'), host path, path in the box]."""
    return [*(["ro", str(p), str(p)] for p in ro), *(["rw", str(p), str(p)] for p in rw),
            *([mode, str(src), dest] for mode, src, dest in at)]


def exposed(binds: list[list[str]], protected: list[Path]) -> list[str]:
    """Why a box with these binds would show a protected path ([] = it shows none): the path is outside the hidden
    roots (the read-only host bind shows it), or a bind is it, holds it or is inside it."""
    why = []
    for p in (Path(x).resolve() for x in protected):
        if not any(p != h and p.is_relative_to(h) for h in HIDDEN):
            why.append(f"{p} is outside {sorted(map(str, HIDDEN))}: every box can read it")
        for _, src, _ in binds:
            s = Path(src).resolve()
            if p.is_relative_to(s) or s.is_relative_to(p):
                why.append(f"the bind of {src} shows {p}")
    return why


def box(rw: list[Path], ro: tuple[Path, ...] | list[Path] = (), at: Binds = ()) -> list[str]:
    """A bubblewrap prefix for code the model wrote or chose: the host is read-only, /home, /run, /tmp and /var are
    empty in-memory mounts private to the command (so the host's pathname sockets there are out of reach too), the PID
    and network namespaces are its own (no host service, loopback included). rw / ro: the only host paths bound back
    writable / readable over the hidden ones; at: binds at another path in the box (mode, host path, path in the box).
    A mount list that shows a PROTECTED path is refused."""
    binds = mounts(rw, ro, at)
    bad = exposed(binds, PROTECTED)
    if bad:
        raise SystemExit("box: refused, it would show what the agent must not see: " + "; ".join(bad))
    MOUNT_LOG.append(binds)
    cmd = ["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc"]
    for p in HIDDEN:
        cmd += ["--tmpfs", str(p)]
    for mode, src, dest in binds:
        cmd += ["--ro-bind" if mode == "ro" else "--bind", src, dest]
    return [*cmd, "--unshare-pid", "--unshare-net", "--die-with-parent"]


def edited(repo: Path, files: Mapping[str, str], names: Iterable[str]) -> list[str]:
    """The named files of a task that are missing from repo or differ from the task's original text, in the order
    given: the scorer's rule for a file that must stay as shipped (check_hidden), and the search loop's for the tests
    a task ships (N5 G622 a). A symbolic link is an edit whatever it points to (lstat: never followed), at the file
    or at any directory between it and the repository root (Codex round 2: a linked tests/ holding a copy)."""
    def linked(name: str) -> bool:
        p = repo
        for part in Path(name).parts:
            p = p / part
            if p.is_symlink():
                return True
        return False
    return [n for n in names if linked(n) or not (repo / n).is_file() or (repo / n).read_bytes() != files[n].encode()]


def editable(task: Mapping[str, Any]) -> list[str]:
    """A task's editable targets (Codex round 6): its recorded list (the task sets record it, derived once when they
    are loaded: the files its reference solution writes), else derived the same way here; a task with neither (a
    unit test's fixture) has every shipped file as a target."""
    if "editable" in task:
        return sorted(task["editable"])
    return sorted(task["solution"]) if "solution" in task else sorted(task["files"])


def restored(task: Mapping[str, Any]) -> list[str]:
    """The shipped files that are not editable targets: written back to their shipped bytes in every copy whose
    tests are run (the scorer's and the search loop's), so a weakened support file the tests import (helpers.py)
    rescues nothing. Not a refusal: an answer that also edits one (a README) is judged as before (coordinator, after
    Codex round 6). What is refused when edited stays each step's own: the files the task lists with None in the
    scorer (the 26/32 rows' rule), the shipped tests in the search loop."""
    return sorted(n for n in task["files"] if n not in editable(task))


def place(dest: Path, name: str, data: bytes) -> None:
    """Write data at dest/name in a harness-owned copy a candidate shaped: a link or a regular file where a directory
    of the path belongs (tests/ linked out of the tree, or replaced by a file: Codex round 3) is removed from the copy
    first, and so is whatever sits at the name itself, so nothing is ever written through a link or outside dest."""
    parts = Path(name).parts
    if not parts or any(x in ("", ".", "..") for x in parts) or Path(name).is_absolute():
        raise ValueError(f"{name}: not a path inside the copy")
    p = dest
    for part in parts[:-1]:
        p = p / part
        if p.is_symlink() or (p.exists() and not p.is_dir()):
            p.unlink()
        p.mkdir(exist_ok=True)
    p = p / parts[-1]
    if p.is_dir() and not p.is_symlink():
        shutil.rmtree(p)
    elif p.is_symlink() or p.exists():
        p.unlink()
    write_new(p, data, dest)  # created anew, never through a link (Codex round 5)


RUNNER_ENV = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": "/tmp", "LANG": "C.UTF-8"}  # claude_env's PATH
TASK_NAME = re.compile(r"[a-z0-9][a-z0-9_-]*")


def fresh(*dirs: Path) -> None:
    """Remove what an earlier score left at the harness's own directories beside a tree (a link is never followed)."""
    for d in dirs:
        if d.is_dir() and not d.is_symlink():
            shutil.rmtree(d)
        elif d.is_symlink() or d.exists():
            d.unlink()


def warm_cache(check: str) -> Path:
    """The harness's build cache for a runner that has one (N5 G751 b; Go: the standard library, compiled once
    instead of in every check, 13-20 s -> under 1 s measured): filled by the runner's `warm` command in a box of its
    own, with the runner's environment, and kept under DEVSET2_DEPS/cache by toolchain version. No agent's code ever
    runs with it writable: check_runner gives each check a private copy, and the agent's box sees it read-only like
    the rest of the host (its own cache is in its HOME)."""
    runner = RUNNERS[check]
    tool = subprocess.run([runner.warm[0], "version"], capture_output=True, text=True, check=True).stdout
    final = DEVSET2_DEPS / "cache" / f"{check}-{hashlib.sha256(tool.encode()).hexdigest()[:16]}"
    if final.is_dir():
        return final
    final.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=final.name + ".", dir=final.parent))
    try:
        subprocess.run([*box([], at=[("rw", tmp, runner.cache)]), "--chdir", "/tmp", *runner.warm], check=True,
                       capture_output=True, stdin=subprocess.DEVNULL, env={**RUNNER_ENV, **runner.env})
        (tmp / "TOOLCHAIN").write_text(tool)
        os.chmod(tmp, 0o755)
        os.rename(tmp, final)  # atomic: a second process that warmed it first wins, and this copy is removed
    except OSError:
        if not final.is_dir():
            raise
    finally:
        fresh(tmp)
    return final


HIDDEN_OUT_CHARS = 8000  # the kept tail of a runner's output: a compiler's first errors and a test summary fit


def check_runner(task: dict, repo: Path) -> tuple[bool, str]:
    """Success of a task that names a runner (`check`, a key of RUNNERS; anything else is refused): the runner's test
    command on the task's hidden test files, in the box (no network, the host read-only, its caches under the box's
    own /tmp, the pinned dependency directory read-only at LANG.DEPS_AT), within HIDDEN_TIMEOUT_S. As in check_hidden
    nothing is written into the agent's tree: the run is in a fresh copy, <repo>.hidden, without what the runner
    drops (the agent's own tests, build output, build scripts and tool configuration), with the shipped files that
    are not editable targets as shipped (restored) and the hidden tests written last, as the runner scores them
    (`scored`). The copy is at TASK_AT/<task name> in the box. Passed: the command exits 0, every test the hidden
    files define ran (at least one), and none did not pass."""
    runner = RUNNERS.get(task["check"])
    if runner is None:
        raise SystemExit(f"task {task['name']!r}: unknown runner {task['check']!r} (known: {sorted(RUNNERS)})")
    if not TASK_NAME.fullmatch(task["name"]):
        raise SystemExit(f"task {task['name']!r}: not a name a directory of the box can take")
    bad = exposed(mounts([repo]), PROTECTED)
    if bad:
        raise SystemExit("box: refused, it would show what the agent must not see: " + "; ".join(bad))
    run_dir, cache = repo.with_name(repo.name + ".hidden"), repo.with_name(repo.name + ".hidden.cache")
    out = run_dir.with_name(run_dir.name + ".out")
    fresh(run_dir, cache, out)
    regular_copy(repo, run_dir, drop=runner.drop)
    for name in restored(task):
        place(run_dir, name, task["files"][name].encode())
    for name, text in task["hidden"].items():
        place(run_dir, name, runner.scored(text).encode())
    at = [("rw", run_dir, f"{TASK_AT}/{task['name']}")]
    if runner.deps:
        at.append(("ro", devset2_deps(), LANG.DEPS_AT))
    try:
        if runner.warm:
            shutil.copytree(warm_cache(task["check"]), cache)
            at.append(("rw", cache, runner.cache))
        r = subprocess.run([*box([], at=at), "--chdir", at[0][2], *runner.argv(sorted(task["hidden"]))], cwd=run_dir,
                           capture_output=True, text=True, errors="replace", stdin=subprocess.DEVNULL,
                           timeout=HIDDEN_TIMEOUT_S, env={**RUNNER_ENV, **runner.env})
    except subprocess.TimeoutExpired:
        return False, f"{HIDDEN_TIMED_OUT} {HIDDEN_TIMEOUT_S} s"
    finally:
        fresh(cache)
    # N5 G774 a: what the runner printed, beside the copy in the work directory (never in a result file: it quotes the
    # hidden tests). A run where no test ran (a compile error) is read from it instead of being rebuilt by hand.
    out.write_text((r.stdout + r.stderr)[-HIDDEN_OUT_CHARS:], errors="replace")
    want, (ran, bad_n) = runner.want(task["hidden"], r.stdout), runner.counts(r.stdout)
    if r.returncode != 0 and (ran, bad_n) == (want, 0):
        return False, f"hidden tests: the run did not finish (rc {r.returncode})"
    ok = r.returncode == 0 < want and (ran, bad_n) == (want, 0)
    return ok, f"hidden tests: {ran} of {want} ran, {bad_n} not passed"


def check_hidden(task: dict, repo: Path) -> tuple[bool, str]:
    """Success of an E2E-2 task: its hidden tests all run and pass, strictly (STRICT_RUNNER: every status but 'pass'
    is not passed); a file listed with None is byte-identical to the original; the tree adds no hook file (planted).
    Every other shipped file that is not an editable target is run as shipped (restored).
    Codex round 5: nothing is written into the agent's tree. The tests run in a fresh copy beside it,
    <repo>.hidden, of its real directories and regular files only (a link the agent left, at a hidden test's name or
    above it, cannot carry a write outside), without any test_hidden_* entry of the agent's (they were always
    replaced), and the hidden tests are written into that copy. A task with a `check` field is judged by the runner
    it names instead (check_runner)."""
    if "check" in task:
        return check_runner(task, repo)
    changed = edited(repo, task["files"], [name for name, text in task["hidden"].items() if text is None])
    if changed:
        return False, f"{changed[0]} was edited"
    added = planted(repo, task["files"])
    if added:
        return False, f"{added[0]} was added: a file a test runner or the interpreter loads on its own"
    shadow = shadows(repo, task["files"])  # Codex round 7: the import-name shadow class, the loop's rule too
    if shadow:
        return False, f"{shadow[0]} shadows a shipped module: refused"
    bad = exposed(mounts([repo]), PROTECTED)  # the copy holds the tree's files: a protected file in it is refused
    if bad:
        raise SystemExit("box: refused, it would show what the agent must not see: " + "; ".join(bad))
    run_dir, tests_dir = repo.with_name(repo.name + ".hidden"), repo.with_name(repo.name + ".hidden.tests")
    fresh(run_dir, tests_dir)  # an earlier score of this tree (the harness's own directories)
    regular_copy(repo, run_dir, drop=lambda rel: Path(rel).name.startswith("test_hidden_"))
    for name in restored(task):  # the support files as shipped, in the copy only
        place(run_dir, name, task["files"][name].encode())
    # Codex round 8: the hidden tests in a directory of their own, bound read-only in the box and outside the copy the
    # agent's code may write while the tests run (code imported by one test cannot rewrite the next)
    tests_dir.mkdir()
    names = [name for name, text in task["hidden"].items() if text is not None]
    for name in names:
        write_new(tests_dir / name, task["hidden"][name].encode(), tests_dir)
    want = sum(len(re.findall(r"^    def test_", task["hidden"][name], re.M)) for name in names)
    nonce = os.urandom(16).hex()
    try:
        # boxed: the hidden tests import the agent's code (Codex G372 r4 #1)
        r = subprocess.run([*box([run_dir], [Path(sys.base_prefix), Path(sys.prefix), tests_dir]),
                            *strict_cmd(names, str(tests_dir))],
                           cwd=run_dir, capture_output=True, text=True, input=nonce + "\n", timeout=HIDDEN_TIMEOUT_S,
                           env=strict_env())
    except subprocess.TimeoutExpired:
        return False, f"{HIDDEN_TIMED_OUT} {HIDDEN_TIMEOUT_S} s"
    results = strict_results(r.stdout, nonce)
    if results is None:
        return False, f"hidden tests: the run did not finish (rc {r.returncode})"
    ran, bad = len(results), sum(not passed_status(status) for _, status in results.values())
    return (ran, bad) == (want, 0), f"hidden tests: {ran} of {want} ran, {bad} not passed"


def wilson95(passed: int, n: int) -> list[float]:
    """The 95% Wilson interval of a pass rate: what a suite of n tasks can and cannot separate (N5 G382)."""
    if not n:
        return [0.0, 0.0]
    z, p = 1.959964, passed / n
    mid, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round(max(0.0, (mid - half) / (1 + z * z / n)), 3), round(min(1.0, (mid + half) / (1 + z * z / n)), 3)]


def continuity_of(suite, names: list[str]) -> tuple[str, ...]:
    """The earlier suite's task names when the run holds all of them and more (a filtered run has no such subset)."""
    c = tuple(suite.CONTINUITY) if suite else ()
    return c if c and set(c) < set(names) else ()


def comparable(a: dict, b: dict) -> list[str]:
    """N5 G422: why two records' timings must not be compared ([] = they may): the expert cache's size at load (it sets
    the hit rate, so tok/s) depends on other processes' device memory, so rows are compared at equal block counts on
    the same engine, model, window and server binary only."""
    why = []
    for k in ("engine", "model_sha256", "server_sha256"):
        if a.get(k) != b.get(k):
            why.append(f"{k} differs")
    sa, sb = a.get("server_startup") or {}, b.get("server_startup") or {}
    for k in ("max_len", "expert_cache_blocks"):
        if sa.get(k) != sb.get(k):
            why.append(f"{k} {sa.get(k)} != {sb.get(k)} (device memory before load {sa.get('device_before_load_mib')} "
                       f"vs {sb.get('device_before_load_mib')} MiB)")
    return why


def score(tasks: list[dict], continuity: tuple[str, ...] = ()) -> dict:
    """The suite's figures: successful tasks per hour of agent wall time (the primary metric), the completion rate
    over every task of the run (a timed-out or skipped task is a failure) with its 95% interval, and the tokens
    spent. `continuity` names the tasks of an earlier, smaller suite: their own figures compare with its runs."""
    if continuity:
        return {**score(tasks), "continuity": score([t for t in tasks if t["name"] in continuity])}
    ran = [t for t in tasks if "turns" in t]
    # a task that connected outside loopback (or ran without its strace log) is not a success, whatever its tests say
    passed = sum(bool(t["success"]) and not t.get("outside_connects") and t.get("strace_present", True) for t in ran)
    wall = round(sum(t["wall_s"] for t in ran), 1)
    turns = [x for t in ran for x in t["turns"]]
    return {"tasks": len(tasks), "passed": passed, "completion_rate": round(passed / len(tasks), 3) if tasks else 0.0,
            "completion_ci95": wilson95(passed, len(tasks)),
            "timeouts": sum(bool(t.get("timeout")) for t in ran), "skipped": len(tasks) - len(ran), "wall_s": wall,
            "successful_tasks_per_hour": round(passed * 3600 / wall, 2) if wall else 0.0, "turns": len(turns),
            "output_tokens": sum(x.get("output_tokens") or 0 for x in turns),
            "prompt_tokens": sum(x.get("prompt_tokens") or 0 for x in turns)}


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


# N5 G603 g: hashing the KAT file reads 18.8 GB per row. A .cbin carries its converter's digest of the blob
# (tools/cbin_checksum.py, blob_sha256): that is the model's identity, with the header's own hash beside it, once the
# blob has been verified against it (hashed once, Codex round 5). Any other file is hashed whole once. Either result
# is cached under CACHE_KEY; a changed key is hashed again. The change time is in the key:
# a user cannot set it, so an in-place rewrite that restores the modification time is still seen (Codex, G621 review).
# E2E1_HASH_CACHE: another cache file.
HASH_CACHE = Path(os.environ.get("E2E1_HASH_CACHE") or Path.home() / ".cache/carthage-e2e/model_sha256.json")
CACHE_KEY = ["path", "size", "mtime_ns", "ctime_ns", "inode"]
NO_DIGEST = "0" * 64  # the converter's placeholder before it seals the file


def _cbin_checksum() -> Any:
    """tools/cbin_checksum.py, the .cbin format's one reader of its header and its blob digest."""
    spec = importlib.util.spec_from_file_location("cbin_checksum", ROOT / "tools/cbin_checksum.py")
    assert spec and spec.loader
    cc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cc)
    return cc


def cbin_digest(path: Path) -> tuple[str, str] | None:
    """(the converter's declared blob_sha256, the sha256 of the header bytes) of a sealed .cbin; None for any other
    file."""
    with path.open("rb") as f:
        try:
            header, n, _ = _cbin_checksum()._layout(f, os.fstat(f.fileno()).st_size)
        except ValueError:  # not a .cbin, or a truncated one
            return None
        f.seek(0)
        head = f.read(16 + n)
    blob = header.get("blob_sha256") if isinstance(header, dict) else None
    if not isinstance(blob, str) or not re.fullmatch(r"[0-9a-f]{64}", blob) or blob == NO_DIGEST:
        return None
    return blob, hashlib.sha256(head).hexdigest()


def blob_sha256(path: Path) -> str:
    """The sha256 of a .cbin's blob as stored (tools/cbin_checksum.py: every byte after the header's padding)."""
    return _cbin_checksum().blob_sha256(str(path))[1]


def model_digest(path: Path, cache: Path | None = None) -> dict[str, Any]:
    """A model file's identity, computed once and then read from the cache (the record says which, and the cache's
    key). A .cbin: its converter's declared blob digest, verified against the blob the first time (Codex round 5: the
    header alone is not trusted; a blob that does not hash to it is refused), with the header's own hash beside it.
    Any other file: the whole file's sha256."""
    cache = cache or HASH_CACHE
    s = path.stat()
    key = [str(path.resolve()), s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_ino]
    found = cbin_digest(path)
    of = "the .cbin blob" if found else "the whole file"
    try:
        entries = json.loads(cache.read_text())
    except (OSError, ValueError):
        entries = []
    entries = entries if isinstance(entries, list) else []
    # only the harness's own verified entries count (Codex round 6): "verified": true, the key and the kind
    hit = next((e.get("sha256") for e in entries if isinstance(e, dict) and e.get("key") == key
                and e.get("of", "the whole file") == of and e.get("verified") is True), None)
    if found and hit == found[0]:
        return {"sha256": hit, "of": of, "header_sha256": found[1], "verified": True, "cache_key": CACHE_KEY,
                "source": "cache: the converter's blob_sha256, verified against the blob by an earlier row"}
    if not found and hit:
        return {"sha256": hit, "of": of, "source": "cache: hashed whole by an earlier row", "cache_key": CACHE_KEY}
    digest = blob_sha256(path) if found else file_sha256(path)
    if found and digest != found[0]:
        raise SystemExit(f"{path}: its blob does not hash to its header's blob_sha256 ({digest} != {found[0]}): the "
                         "model file is refused")
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_name(f"{cache.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps([*entries, {"key": key, "sha256": digest, "of": of, "verified": True}], indent=1) + "\n")
    os.replace(tmp, cache)  # atomic: a reader sees the old list or the new one
    if found:
        return {"sha256": digest, "of": of, "header_sha256": found[1], "verified": True, "cache_key": CACHE_KEY,
                "source": "the converter's blob_sha256, verified now (the blob hashed once), then cached"}
    return {"sha256": digest, "of": of, "source": "hashed now, then cached", "cache_key": CACHE_KEY}


# The reference row (user 2026-11-22: Claude on the same tasks shows what a solved task looks like): the same client,
# box, flags and scorer; claude_upstream.py passes the requests on under the user's own login. The tasks leave the
# machine, so the suites it may run are named here: public exercises, never the held-out set.
CLAUDE_UPSTREAM = Path(__file__).resolve().with_name("claude_upstream.py")
CLAUDE_MODEL = os.environ.get("E2E1_CLAUDE_MODEL", "claude-opus-5-5")
CLAUDE_SUITES = ("e2e2", "devset2")


def model_file(engine: str) -> Path | None:
    """The model file an engine loads (None: the fake engine loads none)."""
    return {"30b": CBIN_30B, "7b": CBIN, "llama30b": GGUF_30B, "kat": CBIN_KAT}.get(engine)


class VramSampler:
    """The device's peak memory.used [MiB] over the run, one nvidia-smi reading every 2 s (None without a GPU)."""

    def __init__(self) -> None:
        self.peak: int | None = None
        self.since: int | None = None  # the peak since the last window()
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def loop(self) -> None:
        while not self.stop.is_set():
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=10).stdout.split()
                self.record([int(x) for x in out])
            except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
                pass
            self.stop.wait(2)

    def record(self, values: list[int]) -> None:
        """One reading, of each device: the fullest device of a multi-GPU host counts."""
        if not values:
            return
        with self.lock:
            self.peak = max(self.peak or 0, *values)
            self.since = max(self.since or 0, *values)

    def window(self) -> int | None:
        """The peak since the last call, and a new window from now (None: no reading in between): one task's."""
        with self.lock:
            peak, self.since = self.since, None
        return peak

    def close(self) -> int | None:
        self.stop.set()
        self.thread.join(15)
        return self.peak


# ---------------------------------------------------------------- the recording proxy

# G389: Claude Code writes today's date after the CWD line of its environment block, so the same task on two days is
# two prompts (queue n32t against n32u: no turn identical, one task flipped). The proxy relays everything verbatim
# except that one line, pinned so rows compare turn for turn across days. The record names it (pinned_date).
PINNED_DATE = "2026-11-14"
_DATE_LINE = re.compile(rb'(CWD: [^"\\]*\\nDate: )\d{4}-\d{2}-\d{2}(?=\\n)')


def pin_date(body: bytes) -> bytes:
    return _DATE_LINE.sub(rb"\g<1>" + PINNED_DATE.encode(), body)


class Proxy:
    def __init__(self, backend_port: int, rawlog: Path) -> None:
        self.backend, self.rawlog, self.task, self.turns = backend_port, rawlog, "", []
        self.requests: list[dict] = []  # every request claude sent (method, path, status), to show it used no other route
        self.failures: list[str] = []
        self.metrics_end: dict[str, float] = {}  # /metrics after the last /v1/messages request (N5 G763)
        self.lock = threading.Lock()
        proxy = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a: Any) -> None:
                pass

            def _relay(self) -> None:
                n = int(self.headers.get("content-length") or 0)
                body = self.rfile.read(n) if n else b""
                try:
                    proxy.relay(self, body)
                except Exception as e:  # recorded, and the client gets an answer instead of a silent reset
                    proxy.failures.append(f"{self.command} {self.path}: {e!r}")
                    try:
                        self.send_error(502, "e2e1 proxy failure")
                    except OSError:
                        pass

            do_GET = do_POST = do_HEAD = _relay

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def metrics(self) -> dict[str, float]:
        req = urllib.request.Request(f"http://127.0.0.1:{self.backend}/metrics",
                                     headers={"authorization": f"Bearer {KEY}"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return parse_metrics(r.read().decode())

    def relay(self, h: BaseHTTPRequestHandler, body: bytes) -> None:
        path = h.path.split("?")[0]
        is_msg = h.command == "POST" and path == "/v1/messages"
        if is_msg:
            body = pin_date(body)
        task = self.task  # the label when the request arrived (a killed task's last request may finish later)
        with self.lock:  # claude -p sends one request at a time; serialised so the metric deltas are per request
            before = self.metrics() if is_msg else {}
            hdrs = "".join(f"{k}: {v}\r\n" for k, v in h.headers.items()
                           if k.lower() not in ("connection", "content-length", "host", "transfer-encoding"))
            raw = (f"{h.command} {h.path} HTTP/1.1\r\nhost: 127.0.0.1:{self.backend}\r\n{hdrs}"
                   f"content-length: {len(body)}\r\nconnection: close\r\n\r\n").encode("latin-1") + body
            parser = SSEParser()
            t_req = time.monotonic()
            with socket.create_connection(("127.0.0.1", self.backend), timeout=TASK_TIMEOUT_S) as s:
                s.sendall(raw)
                while True:
                    chunk = s.recv(65536)
                    if not chunk:
                        break
                    parser.feed(chunk, time.monotonic())
                    try:
                        h.wfile.write(chunk)
                        h.wfile.flush()
                    except OSError:
                        break
            h.close_connection = True
            self.requests.append({"task": task, "method": h.command, "path": h.path, "status": parser.status})
            if not is_msg:
                return
            after = self.metrics_end = self.metrics()
            try:
                req = json.loads(body)
            except ValueError:
                req = None
            rec = turn_record(t_req, parser.status, parser.frames, metrics_delta(before, after), req)
            if parser.status != 200:
                rec["error_body"] = snippet(parser.body.decode("utf-8", "replace"))
            rec["task"] = task
            self.turns.append(rec)
            with self.rawlog.open("a") as f:
                f.write(json.dumps({"task": task, "request": req, "status": parser.status,
                                    "frames": [[round(t - t_req, 4), e, d] for t, e, d in parser.frames]}) + "\n")

    def close(self) -> None:
        self.httpd.shutdown()


# ---------------------------------------------------------------- the run

def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def max_len(engine: str) -> int:
    return {"30b": MAX_LEN_30B, "llama30b": MAX_LEN_LLAMA30B, "kat": MAX_LEN_KAT, "claude": MAX_LEN_KAT}.get(engine, MAX_LEN_7B)


def serve_30b(keyfile: Path, port: int, window: int) -> tuple[list[str], dict[str, str]]:
    """The 30B's serve command and its environment: the one definition, shared with tools/claude_code.py (N5 G402)."""
    # whole 512-row chunks are reused: exact by construction (no MoE row class yet, G355 c)
    cmd = [str(SERVER), "--model-dir", str(TOKDIR_30B), "--api-key-file", str(keyfile), "--port", str(port),
           "--model-id", "qwen3-coder-30b-a3b", "--model-alias", ALIAS, "--rate-per-minute", "0", "--max-tokens-cap",
           str(MAX_TOKENS_CAP), "--cbin", str(CBIN_30B), "--max-len", str(window), "--reuse", "512", "--warm",
           "--messages-greedy"]  # G417: a client that asks for sampling still gets the same tokens on a rerun
    # G359 / G360: the default placement is the session-adaptive expert cache, sized by the server under the cap
    env = {"VRAM_KILL_MB": "3600"}
    if window > 8192:
        env["CARTHAGE_ROPE_TABLE"] = str(ROPE_30B)
    return cmd, env


def serve_kat(keyfile: Path, port: int, window: int, thinking: str) -> tuple[list[str], dict[str, str]]:
    """KAT's serve command and its environment (N5 G621 a): the flags of the preflight's wrapper (research/n5/results/
    n35/e2e_preflight/kat_server.sh) without its expert-cache workaround. --no-warm: the server refuses its idle
    re-prefill on a family with recurrent state (native/server_main.cpp); --reuse 512: snapshot reuse on the R = 512
    grid (stage 6 P3). thinking: one of THINKING."""
    if thinking not in THINKING:
        raise ValueError(f"thinking must be one of {THINKING}, not {thinking!r}")
    cmd = [str(SERVER), "--model-dir", str(TOKDIR_KAT), "--api-key-file", str(keyfile), "--port", str(port),
           "--model-id", MODEL_ID_KAT, "--model-alias", ALIAS, "--rate-per-minute", "0", "--max-tokens-cap",
           str(MAX_TOKENS_CAP), "--cbin", str(CBIN_KAT), "--max-len", str(window), "--reuse", "512", "--no-warm",
           "--messages-greedy", *(["--thinking", "off"] if thinking == "off" else [])]
    return cmd, dict(KAT_ENV)


def is_binary(path: Path) -> bool:
    """An ELF executable (not a script that wraps one)."""
    try:
        with path.open("rb") as f:
            return f.read(4) == b"\x7fELF"
    except OSError:
        return False


def server_binary(cmd: list[str]) -> Path:
    """The executable a server command runs, past setpriv and any symbolic link: what the record names and hashes."""
    return Path(os.path.realpath(cmd[3] if cmd[0] == "setpriv" else cmd[0]))


IMAGES: dict[int, dict[str, Any]] = {}  # pid -> the image running_is_configured checked (stack() takes it over)


def running_is_configured(p: subprocess.Popen, cmd: list[str]) -> dict[str, Any]:
    """The process that answers is the configured server (Codex, G621 review): an ELF launcher that execve()s another
    binary passes is_binary, so the running image (/proc/<pid>/exe, past setpriv's own execve) must be the file the
    record names (server_binary), path and bytes. A mismatch stops the server and refuses the row. Returns the image:
    its digest, taken here once from the running image (the record keeps it: a file replaced later changes nothing,
    Codex round 2), and its device and inode, checked again before teardown (image_problem)."""
    want = server_binary(cmd)
    exe = Path(f"/proc/{p.pid}/exe")
    try:
        digest, s = file_sha256(exe), os.stat(exe)
        same = Path(os.readlink(exe)) == want and digest == file_sha256(want)
    except OSError:
        digest, s, same = "", None, False
    if not same or s is None:
        stop_server(p)
        raise SystemExit(f"the running server ({exe}) is not the configured server {want}: refused (a launcher that "
                         "runs another binary, or a file replaced since it started)")
    return {"path": str(want), "sha256": digest, "device": s.st_dev, "inode": s.st_ino}


def image_problem(p: subprocess.Popen, image: dict[str, Any] | None) -> str | None:
    """Why the running server is no longer the image checked at start (None: it is, or nothing was checked, or it
    has exited: that is the teardown's server_rc)."""
    if image is None or p.poll() is not None:
        return None
    try:
        s = os.stat(f"/proc/{p.pid}/exe")
    except OSError as e:
        return f"its image cannot be read: {e}"
    if (s.st_dev, s.st_ino) != (image["device"], image["inode"]):
        return f"device/inode {s.st_dev}/{s.st_ino}, checked {image['device']}/{image['inode']}"
    return None


def server_identity(st: Any) -> tuple[Path, str]:
    """The server a row records, path and digest: with a checked image both come from the check after start (the
    configured path is not resolved again: a symlink retargeted during the row names another file, Codex round 3);
    an engine without that check gives its binary file, hashed now."""
    image = getattr(st, "image", None)
    if image:
        return Path(image["path"]), image["sha256"]
    binary = server_binary(st.cmd)
    return binary, file_sha256(binary)


def has_flag(server: Path, flag: str) -> bool:
    """Does this carthage-server list the option? Positive evidence only: a line of its --help output that starts with
    the option itself (`--thinking off|client ...`, `--thinking=...`). Anything else (no --help, an unknown-option
    refusal, a mention inside other text, a crash) is not evidence, and the caller refuses."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CARTHAGE_", "ANTHROPIC_"))}
    try:
        r = subprocess.run([str(server), "--help"], capture_output=True, text=True, errors="replace", timeout=60, env=env)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return re.search(rf"^\s*{re.escape(flag)}(?=[\s=]|$)", f"{r.stdout}\n{r.stderr}", re.MULTILINE) is not None


def stop_server(p: subprocess.Popen) -> None:
    """Stop a server and reap it: SIGTERM, SERVER_STOP_S of grace, then SIGKILL. The kill and the reap run whatever
    happens in between (an interrupted wait included), so no next attempt starts beside it on the GPU."""
    try:
        p.terminate()
        p.wait(SERVER_STOP_S)
    except subprocess.TimeoutExpired:
        pass
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()


class ServerStartFailure(SystemExit):
    """The server exited, or never answered, during its bring-up: an infrastructure failure, not the agent's. A
    SystemExit, as before, for the callers that stop there; cmd is the command that was started."""

    def __init__(self, message: str, cmd: list[str]) -> None:
        super().__init__(message)
        self.cmd = cmd


def gpu_lock_held() -> bool:
    """Is the GPU measuring lock held by this process tree? tools/measuring_lock.py's own check (_nested: a live
    ancestor holds it), read with the lock directory of the moment (CARTHAGE_LOCKDIR)."""
    spec = importlib.util.spec_from_file_location("measuring_lock", ROOT / "tools/measuring_lock.py")
    assert spec and spec.loader
    ml = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ml)
    return bool(ml._nested())


def start_server(engine: str, work: Path, port: int, fake_text: str,
                 thinking: str = "off") -> tuple[subprocess.Popen, list[str], Path]:
    """thinking: the KAT server's setting (THINKING); the other engines take none. A real engine (anything but the
    fake one) starts only under the GPU measuring lock, checked before any process is spawned (2026-11-19: a dry
    script started KAT on the GPU outside the lock once the build gained --thinking)."""
    if engine not in ("fake", "claude") and not gpu_lock_held():
        raise SystemExit(f"--engine {engine}: refused, the GPU measuring lock is not held by this process tree: run "
                         "it under `python3 tools/measuring_lock.py run -- ...` (GPU work is serialized through it)")
    if engine == "kat":  # refused before anything starts: a configuration error, not an infrastructure failure
        if not is_binary(SERVER):
            raise SystemExit(f"--engine kat: {SERVER} is not an executable binary (a wrapper script?): the record "
                             "must name and hash the server that runs; give the build's carthage-server")
        if thinking == "off" and not has_flag(SERVER, "--thinking"):
            raise SystemExit(f"--engine kat, thinking off: {SERVER} has no --thinking flag (no `--thinking` option "
                             "line in its --help output; N5 G621 c: the server change that adds it is not in this "
                             "build); refused rather than run with the model's thinking on. Build a server with the "
                             "flag, or set thinking to 'client' on purpose")
    keyfile = work / "key"
    keyfile.write_text(KEY + "\n")
    os.chmod(keyfile, 0o600)
    common = ["--model-dir", str(TOKDIR), "--api-key-file", str(keyfile), "--port", str(port), "--model-id", MODEL_ID,
              "--model-alias", ALIAS, "--rate-per-minute", "0", "--max-tokens-cap", str(MAX_TOKENS_CAP)]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CARTHAGE_", "ANTHROPIC_"))}
    if engine == "claude":  # the reference row: no local model, the requests go to Anthropic's API
        cmd = ["setpriv", "--pdeathsig", "TERM", sys.executable, str(CLAUDE_UPSTREAM), "--port", str(port), "--model",
               CLAUDE_MODEL, "--alias", ALIAS, "--api-key-file", str(keyfile)]
        env = dict(os.environ)
    elif engine == "fake":
        cmd = [str(SERVER), *common, "--fake-engine", fake_text, "--fake-delay-ms", "5", "--max-len", str(MAX_LEN_7B),
               "--reuse", "512", "--warm"]
    elif engine == "30b":
        cmd, env_30b = serve_30b(keyfile, port, MAX_LEN_30B)
        cmd = ["setpriv", "--pdeathsig", "TERM", *cmd, *os.environ.get("E2E1_SERVER_ARGS", "").split()]
        env.update(env_30b)
        if os.environ.get("E2E1_KV_ELASTIC"):  # N5 G380 b: 0 = the fixed KV layout (the A/B's baseline row)
            env["CARTHAGE_KV_ELASTIC"] = os.environ["E2E1_KV_ELASTIC"]
        if os.environ.get("E2E1_LOOKUP_TRACE"):  # N5 G387: each lookup request's ids and timed steps, in the work dir
            env["CARTHAGE_LOOKUP_TRACE"] = str(work / "lookup_trace.jsonl")
    elif engine == "kat":
        cmd, env_kat = serve_kat(keyfile, port, MAX_LEN_KAT, thinking)
        # E2E1_SERVER_ARGS as on the 30B (recorded in server_cmd): e.g. G532's --repeat-turn arms
        cmd = ["setpriv", "--pdeathsig", "TERM", *cmd, *os.environ.get("E2E1_SERVER_ARGS", "").split()]
        env.update(env_kat)
    elif engine == "llama30b":  # greedy (temperature 0 unless a request sets one); no carthage_* metrics: those fields stay empty
        cmd = ["setpriv", "--pdeathsig", "TERM", str(LLAMA_SERVER), "-m", str(GGUF_30B), "--host", "127.0.0.1", "--port",
               str(port), "--api-key-file", str(keyfile), "-a", ALIAS, "-c", str(MAX_LEN_LLAMA30B), "-np", "1", "--metrics",
               "--temp", "0", "--seed", "0", "-ngl", LLAMA_NGL, "--jinja", *LLAMA_ARGS]
    else:
        cmd = ["setpriv", "--pdeathsig", "TERM", str(SERVER), *common, "--cbin", str(CBIN), "--bpts", "--max-len",
               str(MAX_LEN_7B), "--lo-cache-mb", "0", "--reuse", "64", "--warm"]
        env.update(CARTHAGE_DRAFT_TAU="0.4", OMP_WAIT_POLICY="ACTIVE", OMP_NUM_THREADS="10", VRAM_KILL_MB="3600",
                   CARTHAGE_ROPE_TABLE=str(ROPE10240))
    log = work / "server.err"
    p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=log.open("w"), env=env)
    for _ in range(1200):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/{'health' if engine == 'llama30b' else 'healthz'}",
                                        timeout=1) as r:
                if r.status == 200:
                    if engine == "kat":
                        IMAGES[p.pid] = running_is_configured(p, cmd)
                    return p, cmd, log
        except OSError:
            if p.poll() is not None:
                raise ServerStartFailure(f"carthage-server exited rc {p.returncode}: {log.read_text()[-2000:]}", cmd) from None
            time.sleep(0.5)
    stop_server(p)  # reaped, by force if it ignores the signal: the rerun must not start beside it on the GPU
    raise ServerStartFailure("carthage-server: no /healthz within 600 s", cmd)


# N5 G384: Claude Code's Bash tool defines grep as a function over its embedded ugrep, which searches files in parallel
# and prints them in a varying order (6 orders in 60 runs of one command [measured]); the model reads that output, so a
# task was not reproducible. zsh reads this file before the tool's snapshot defines the function; the trap then adds
# ugrep's --sort (by name) to it, before the first command runs. Other shells are not covered (the dry run checks).
ZSHENV = ("TRAPDEBUG() { [[ ${functions[grep]} == *--ignore-files* && ${functions[grep]} != *--sort* ]] && "
          "functions[grep]=${functions[grep]//--ignore-files/--sort --ignore-files} }\n")


# Claude Code 2.1.322's compaction (N5 G408, results/claude_backend/cc_trace, runs f1-f5) [measured]: with a model name
# that does not start with claude- and CLAUDE_CODE_MAX_CONTEXT_TOKENS=D, it summarises once the last reply's input +
# output usage and its estimate of the new messages reach D - max_out - CLIENT_COMPACT_MARGIN; the estimate fired up to
# CLIENT_LATE_TOKENS early or late of the server's count. The summary request is the conversation + an instruction of
# SUMMARY_INSTRUCTION_TOKENS (the 30B tokenizer's count of cc_trace/summary_instruction.txt) asking max_out.
TRACED_CLIENT = "2.1.322"  # the Claude Code these rules were measured on
CLIENT_COMPACT_MARGIN = 13000
CLIENT_LATE_TOKENS = 535
SUMMARY_INSTRUCTION_TOKENS = 1293
FIRST_REQUEST_TOKENS = 1178  # a --bare session's first request: the larger of the server's count of the fixture
# (1,074, tests/test_server_messages.py TOKENS["bare"]) and cc_trace's estimate of 2.1.322's (1,178)
# N5 G413: one tool result is capped so that after a summary (first request + summary) it still fits under T: the
# Read cap in tokens (the client counts with the server's count_tokens, exactly) and the Bash cap in characters at
# the 30B tokenizer's floor of 1.0 character a token (the 1st percentile of 23,871 chunks of this repository's text:
# numbers and JSON [measured]). A Bash output above its cap still arrives as a preview of up to 2,412 characters
# (cc_trace b_* runs [measured]), so the cap is never below that: under TOOL_RESULT_FLOOR neither cap nor proactive
# compaction is set, the window is too small for them and the server's refusal (G407) is the path.
TOOL_RESULT_FLOOR = 2412


def compact_point(window: int) -> int:
    """T: the largest prompt whose summary request (prompt + instruction + the client's late estimate) still gets
    its whole reply in the window."""
    return window - MAX_TOKENS_CAP - SUMMARY_INSTRUCTION_TOKENS - CLIENT_LATE_TOKENS


def tool_result_cap(window: int) -> int | None:
    """The largest tool result (tokens) that still fits under T after a summary: T - first request - summary - 1."""
    c = compact_point(window) - FIRST_REQUEST_TOKENS - MAX_TOKENS_CAP - 1
    return c if c >= TOOL_RESULT_FLOOR else None


def declared_window(window: int) -> int | None:
    """The CLAUDE_CODE_MAX_CONTEXT_TOKENS that makes the client compact at T: D = T + max_out + margin. None when no
    capped tool result fits after a summary (a summary could be over T again: D 8,192 thrashed)."""
    return compact_point(window) + MAX_TOKENS_CAP + CLIENT_COMPACT_MARGIN if tool_result_cap(window) else None


def client_env(port: int, key: str, window: int) -> dict[str, str]:
    """What points Claude Code at a loopback server: the one definition, shared with tools/claude_code.py (N5 G402).
    The key is a bearer token: as ANTHROPIC_API_KEY the client asks on first use whether to take it (No preselected) and
    otherwise uses a stored subscription login (N5 G442)."""
    d, cap = declared_window(window), tool_result_cap(window)
    caps = {"CLAUDE_CODE_FILE_READ_MAX_OUTPUT_TOKENS": str(cap), "BASH_MAX_OUTPUT_LENGTH": str(cap)} if cap else {}
    return {
        "ANTHROPIC_BASE_URL": f"http://127.0.0.1:{port}", "ANTHROPIC_AUTH_TOKEN": key,
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1", "DISABLE_TELEMETRY": "1", "DISABLE_ERROR_REPORTING": "1",
        "DISABLE_AUTOUPDATER": "1", **({"CLAUDE_CODE_MAX_CONTEXT_TOKENS": str(d)} if d else {}), **caps,
        "CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(MAX_TOKENS_CAP), "ANTHROPIC_MODEL": ALIAS, "ANTHROPIC_SMALL_FAST_MODEL": ALIAS,
    }


def claude_env(home: Path, proxy_port: int, window: int = MAX_LEN_7B) -> dict[str, str]:
    """A minimal environment: nothing inherited but the locale; the endpoint is the loopback proxy only."""
    (home / ".claude").mkdir(parents=True, exist_ok=True)
    (home / "tmp").mkdir(exist_ok=True)
    (home / ".zshenv").write_text(ZSHENV)
    return {
        "PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": str(home), "CLAUDE_CONFIG_DIR": str(home / ".claude"),
        "TMPDIR": str(home / "tmp"), "LANG": os.environ.get("LANG", "C.UTF-8"), "TERM": "dumb",
        **client_env(proxy_port, KEY, window),
    }


# G372: prompt / permission variants judged by E2E-2 against the plain run (the record carries the variant and the
# system prompt's hash). 'run': the agent may execute python3, so it tests code instead of tracing it in prose.
TERSE = ("Do not trace code by hand or narrate your reasoning in prose: act with tools. Keep text between tool calls "
         "to one short sentence and the final answer to two sentences.")
# G378 (the transcript review of queue n32k): 'short' binds the repository at SHORT inside the box (the work
# directory's absolute path was 16% of the output tokens), 'open' drops the Bash permission filter (the box is the
# guard) and names the tools that exist there, 'edits' and 'check' are one instruction each.
SHORT = "/tmp/w"
OPEN = ("Bash runs any command. There is no pytest: run tests with python3 -m unittest. Put a script of more than one "
        "line in a file and run the file.")
EDITS = ("In Edit, old_string is the shortest unique snippet around the change, never a whole function. Send "
         "independent tool calls together in one message.")
CHECK = ("Before the final answer, run code that checks every requirement stated in the task and the docstrings, "
         "and fix what fails.")
# G378 g (queue n32l): OPEN's unittest sentence sent the model writing test suites (+63 turns), CHECK was unbounded.
# 'free' is the permission bypass alone, 'verify' one bounded check.
VERIFY = ("After the last edit, run exactly one python3 command that asserts each requirement and example stated in the "
          "task and the docstrings; after a rename, grep for the old name. If it passes, answer. Do not write test files.")
# G781 (the reference comparison): the reference read 5.6 files before its first edit, this model 1.6 [measured].
# 'read' is a word of a task set (the hygiene rule below), hence 'open'.
READALL = "Before the first edit, open every file of the repository in full, the tests included, in one message."
# G390 (the failing-task review of queues n32t / n32u): two turns lost to the tools, stated as facts, no instruction.
HINT = "A python3 -c command must be a single line with no # comments. pytest is not installed."
# G461 (the transcript study of queue n34a's kat_off): 'nohdr' removes the client's per-conversation first system
# block (a billing header whose suffix differs per prompt, so no prefix is shared across tasks); 'nodesc' drops the
# Bash description nobody reads (7.0% of kat_off's output characters).
NODESC = "Never fill the description field of a Bash call."
# N5 G635 (stage 7, research/n5/results/n35/stage7/failures.md): the client's Bash validator rule, stated once. Its two
# rejections in the stage 7 transcripts: "Newline followed by # inside a quoted argument can hide arguments from path
# validation" and "Contains brace with quote character (expansion obfuscation)" (a heredoc too). G390's HINT states
# the first, but its wording names a task word, so it is restated here.
VALIDATOR = ("Claude Code's Bash tool refuses two shapes of command before they execute: a quoted argument with a "
             "newline followed by # (so python3 -c code must have no # comments), and a { or } beside a quote "
             "character, heredocs included. Keep such code in a new .py file (Edit with an old_string of \"\" creates "
             "it) and execute that file with python3. pytest is not installed.")
# N5 G636: one general self-check of the stated specification before the end (11 stage 7 task-row failures stopped
# with a stated rule unchecked). It names no task, file or function (prompt_hygiene below).
SELFCHECK = ("Before you finish, list every rule that the task statement and the docstrings state (input ranges, "
             "inputs with nothing in them, boundary inputs, exception types, formatting details), check each rule "
             "with a quick test, and fix whatever fails.")
# N5 G698 (a) (research/n5/plans/2026-11-20_g698_clause_checklist.md): requirement alignment BEFORE the first edit.
# Against SELFCHECK: earlier (the model is not yet anchored on its own code), each rule carries the result the
# specification gives for one boundary input (never the code's output), every documented function is covered and not
# only the one a visible test fails on, and nothing asks for a test. `terse` caps text, so the list is exempt in words.
CLAUSES = ("Before you edit any file, list every rule that the task statement and the documentation in the code "
           "state, for every function and not only the one a visible test fails on, each as `input -> result` with "
           "one boundary input (nothing in it, zero, a negative number, a tie, an input exactly on each stated limit, each error). "
           "This list is exempt from every limit on text. Each result is the one the specification says, never the "
           "one the code gives. After that, edit until the code gives every result of the list.")
# N5 G533 / G636: the general lessons file (L1-L5 of the stage 7 diagnosis, reworded so that none names a task)
LESSONS_FILE = ROOT / "research/n5/results/n37/lessons/lessons.md"
LESSONS = LESSONS_FILE.read_text().strip()
# 'build' (N5 G744 b): what 'run' is for Python, for the languages of RUNNERS: the agent may run their tool itself
# (AGENT_ALLOWED), offline (AGENT_ENV), with the offline dependency directory in its box (sandbox_cmd). No text.
VARIANT_ENV = {"nohdr": {"CLAUDE_CODE_ATTRIBUTION_HEADER": "0"}, "build": LANG.AGENT_ENV}
VARIANTS = {"run": ["Bash(python3:*)", "Bash(python:*)"], "build": LANG.AGENT_ALLOWED, "terse": TERSE, "short": None,
            "open": OPEN, "edits": EDITS, "check": CHECK, "free": None, "verify": VERIFY, "hint": HINT,
            "readall": READALL, "nohdr": None, "nodesc": NODESC, "validator": VALIDATOR, "selfcheck": SELFCHECK, "lessons": LESSONS,
            "clauses": CLAUSES}


# ---------------------------------------------------------------- prompt hygiene (the user, 2026-11-19)
# Nothing may be tuned to a task set: no task, file or function name of it appears in a prompt, a rule or a lesson.
# One implementation, shared with the search loop (n36/evolve.py prompt_hygiene and heldout_hygiene).
HYGIENE_GROUPS = ("files", "hidden", "solution")


def task_sets() -> dict[str, Callable[[], list[dict]]]:
    """The task sets every prompt text is checked against, by name -> a loader: E2E-2 and the held-out set (N5 G633,
    loaded by heldout_tasks: its digest checked). A test plugs in its own."""
    return {"e2e2": lambda: e2e2_tasks().TASKS, "heldout": lambda: heldout_tasks().TASKS}


def task_words(tasks: list[dict], groups: tuple[str, ...] = HYGIENE_GROUPS) -> set[str]:
    """Every word that names something of a task: the task, its files (with and without the suffix), and each function
    and class defined in its files, its hidden tests and its solution (of the given groups)."""
    words: set[str] = set()
    for t in tasks:
        words.add(t["name"])
        for group in groups:
            for name, text in t[group].items():
                words |= {name, Path(name).stem}
                words |= set(re.findall(r"^\s*(?:async\s+def|def|class)\s+(\w+)", text or "", re.MULTILINE))
    return words


def heldout_words(tasks: list[dict], groups: tuple[str, ...] = HYGIENE_GROUPS) -> set[str]:
    """What names something of the held-out set (research/n5/results/n37/heldout/README.md): task_words (each task,
    its files with and without the suffix, every function and class of the given groups) and each task's module
    name. No word is exempt, plain English ones included (coordinator, after Codex round 2: 'Call verse to construct
    each stanza' names a held-out reference's function)."""
    return task_words(tasks, groups) | {t["name"].replace("-", "_") for t in tasks}


def set_words(name: str, tasks: list[dict], groups: tuple[str, ...] = HYGIENE_GROUPS) -> set[str]:
    """The words of a task set by its name: the held-out set's strict rule (heldout_words), task_words otherwise."""
    return (heldout_words if name == "heldout" else task_words)(tasks, groups)


def name_hits(texts: Mapping[str, str], words: Iterable[str]) -> list[str]:
    """Each word found in a text as a whole word, whatever its case ([] = none), as 'where: word'. The one matcher
    of every hygiene check (this harness's variants, the search loop's prompts and lessons files)."""
    ordered = sorted(words)
    return [f"{where}: {w!r}" for where, text in sorted(texts.items()) for w in words_found(text, ordered)]


def words_found(text: str, words: Iterable[str]) -> list[str]:
    """The words found in the text as whole words, whatever their case, in the given order (name_hits' matcher)."""
    return [w for w in words if re.search(rf"(?<!\w){re.escape(w)}(?!\w)", text, re.IGNORECASE)]


def text_hygiene(texts: Mapping[str, str], tasks: list[dict], groups: tuple[str, ...] = HYGIENE_GROUPS) -> list[str]:
    """Task-specific text ([] = none): each task word found in a text as a whole word, whatever its case."""
    return name_hits(texts, task_words(tasks, groups))


#   A run refuses a selected variant whose text names something of any task set: every variant with a text, the ones
# older than the rule too (Codex round 4, #3; several name a common word that is also a task word, such as HINT's
# 'line': they are refused, not exempt). TASK_BLIND: the variants written under the rule (no hit at all).
TASK_BLIND = ("validator", "selfcheck", "lessons", "clauses", "readall")
#   The exemptions, each for one word of one text: (variant, sha256 of its text, word) -> why. A changed text has
# another digest, so its exemption is gone; any other word of the same text is still refused.
HYGIENE_EXEMPT = {
    ("terse", "2c2600e8cbfea911f485cc572f561028835dde7fe384262a84bc93060a982323", "answer"):
        "TERSE is the stage 7 baseline's text (research/n5/results/n35/stage7: --variant run,short,terse) and the "
        "experiment's prompts are frozen; 'the final answer' is plain English written before the held-out set "
        "existed, where `answer` is a function name (coordinator, 2026-11-20, after Codex round 4)",
}


def unexempt_hits(variant: Iterable[str], sets: Mapping[str, Callable[[], list[dict]]] | None = None) -> list[str]:
    """variant_hygiene's hits without the pinned exemptions (HYGIENE_EXEMPT), in its 'set: variant name: word' form."""
    sets = task_sets() if sets is None else sets
    names = sorted(n for n in variant if isinstance(VARIANTS[n], str))
    digest = {n: hashlib.sha256(VARIANTS[n].encode()).hexdigest() for n in names}
    return [f"{name}: variant {n}: {w!r}" for name, load in sorted(sets.items())
            for words in [sorted(set_words(name, load()))] for n in names
            for w in words_found(VARIANTS[n], words) if (n, digest[n], w) not in HYGIENE_EXEMPT]


def refuse_task_names(variant: Iterable[str], sets: Mapping[str, Callable[[], list[dict]]] | None = None) -> None:
    found = unexempt_hits(variant, sets)
    if found:
        raise SystemExit(f"prompt hygiene: a variant names a task: {found}")


def variant_texts(variant: Iterable[str]) -> dict[str, str]:
    """The system-prompt text each named variant adds."""
    return {f"variant {n}": VARIANTS[n] for n in variant if isinstance(VARIANTS[n], str)}


def variant_hygiene(variant: Iterable[str], sets: Mapping[str, Callable[[], list[dict]]] | None = None) -> list[str]:
    """The variants' texts against every task set (default: task_sets())."""
    sets = task_sets() if sets is None else sets
    texts = variant_texts(variant)
    return [f"{name}: {hit}" for name, load in sorted(sets.items()) for hit in name_hits(texts, set_words(name, load()))]


def variant_env(variant: tuple[str, ...]) -> dict[str, str]:
    """The environment a variant adds to the client's."""
    return {k: v for n in variant for k, v in VARIANT_ENV.get(n, {}).items()}


CLIENT_FLAGS = ["--bare", "--tools", "Bash,Read,Edit"]  # the measured client (shared with tools/claude_code.py)


def parse_variant(text: str) -> tuple[str, ...]:
    names = tuple(sorted({x for x in text.split(",") if x}))
    if set(names) - set(VARIANTS):
        raise SystemExit(f"unknown variants: {sorted(set(names) - set(VARIANTS))}")
    return names


# N5 G622 b (Codex): a read-only session runs in the client's own plan mode, reading only: no mutating tool runs, so
# nothing is written anywhere (a copy of the tree under HOME or /tmp included); the box binds the tree read-only too
PLAN_PERMISSIONS = ["--permission-mode", "plan", "--allowedTools", "Read",
                    "--disallowedTools", "Bash", "Edit", "Write", "NotebookEdit"]


def claude_cmd(claude: str, prompt: str, strace_log: Path, variant: tuple[str, ...] = (),
               read_only: bool = False) -> list[str]:
    allowed = ["--permission-mode", "acceptEdits", "--allowedTools", *ALLOWED, *git_read_rules("short" in variant),
               *(VARIANTS["run"] if "run" in variant else []), *(VARIANTS["build"] if "build" in variant else []),
               "--disallowedTools", *DENIED]
    text = " ".join(v for v in (VARIANTS[n] for n in variant) if isinstance(v, str))
    permissions = PLAN_PERMISSIONS if read_only else \
        ["--permission-mode", "bypassPermissions"] if {"open", "free"} & set(variant) else allowed
    # N5 G778: `--last` ends the session with the client; without it strace waits for a daemon the tools left behind.
    return ["strace", "-f", "-qq", "-e", "trace=connect", "-e", "signal=none", "-o", str(strace_log),
            "python3", "-I", str(strace_log.with_name("net_relay.py")), "--last", claude, "-p", prompt, *CLIENT_FLAGS, "--output-format", "json", *permissions,
            "--system-prompt-snapshot", "on", "--no-session-persistence",
            *(["--append-system-prompt", text] if text else [])]


def sandbox_cmd(repo: Path, home: Path, strace_log: Path, claude: str, port: int, sock: Path,
                short: bool = False, read_only: bool = False, build: bool = False) -> list[str]:
    """The agent's box (G372, Codex r1-r4): its tools execute code (pytest, python3 with 'run'). Writable: its HOME,
    this task's repository and its strace log, nothing else (not the other tasks' repositories). The one route out of
    its network namespace is net_relay.py: 127.0.0.1:port inside -> the Unix socket in sock (a short path: sun_path
    holds 108 bytes) -> the harness's proxy. short: the repository is bound at SHORT only, and the agent starts there.
    read_only: the repository is bound read-only (N5 G622 b: a turn that must not edit, such as the search loop's plan
    turn); its HOME and its strace log stay writable. build (the `build` variant): the offline dependency directory,
    when there is one, is bound read-only at LANG.DEPS_AT, where the variant's environment points the tools, and
    cargo's registry configuration is put in the agent's HOME."""
    if short and (Path(*repo.resolve().parts[:2]) not in HIDDEN or repo.resolve().is_relative_to(home.resolve())
                  or any(p.resolve().is_relative_to(SHORT) for p in (repo, home, strace_log))):
        # the read-only host bind, or the home bind, would still show it under its long path; SHORT would cover the rest
        raise SystemExit(f"--variant short: the repository must be under one of {sorted(map(str, HIDDEN))}, outside "
                         f"HOME, and the work directory outside {SHORT}")
    relay = strace_log.with_name("net_relay.py")
    strace_log.touch()
    mode = "ro" if read_only else "rw"
    at: list[tuple[str, Path, str]] = [(mode, repo, SHORT)] if short else []
    if build and DEVSET2_DEPS.is_dir():
        deps = devset2_deps()  # the agent's tools run only the pinned packages, as the scorer does
        at.append(("ro", deps, LANG.DEPS_AT))
        # N5 G775: a repository with a package.json gets the pinned packages where its tools look first, as an
        # installed checkout has them (`ls node_modules`, `npx jest`, `node_modules/.bin/jest`); without them the
        # agent spent the task on `npm install` (43 registry errors in one task, d2_js1b). Read-only; the scorer's
        # copy takes regular files only, so the mount point it leaves in the tree is an empty directory there, and
        # git is told to ignore it.
        modules = deps / LANG.NODE_MODULES
        if (repo / "package.json").is_file() and modules.is_dir() and not read_only:
            at.append(("ro", modules, f"{SHORT if short else repo}/node_modules"))
            exclude = repo / ".git/info/exclude"  # as a checkout's .gitignore has it: not an untracked change
            if exclude.parent.is_dir() and "node_modules/" not in (exclude.read_text() if exclude.is_file() else ""):
                with exclude.open("a") as f:
                    f.write("node_modules/\n")
        src, dest = deps / LANG.AGENT_CARGO[0], home / LANG.AGENT_CARGO[1]
        if src.is_file() and not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)
    plain = not short and not read_only
    rw = [home, repo, strace_log] if plain else [home, strace_log]
    ro = [Path(claude), relay, *([repo] if read_only and not short else [])]
    return [*box(rw, ro, [*at, ("ro", sock, "/tmp/e2e1")]), *(["--chdir", SHORT] if short else []),
            "--setenv", "TMPDIR", BOX_TMPDIR, "sh", "-c", FIX_TMP, "sh",
            "python3", "-I", str(relay), str(port), "/tmp/e2e1/proxy.sock"]


# N5 G740 (1): /tmp is a fresh tmpfs in every box, so its time ("..", seen from SHORT) was the box's start time, which
# `ls -la` shows and two runs of a task then read differently. The client's temporary files go one level down
# (TMPDIR) and the client's own directory is made first; /tmp gets REPO_TIME last. A command that writes /tmp itself
# still moves it (measured by the paired rows, not prevented here).
BOX_TMPDIR = "/tmp/t"
FIX_TMP = f'mkdir -p {BOX_TMPDIR} /tmp/claude-$(id -u) && touch -h -d @{REPO_TIME} /tmp && exec "$@"'


def run_task(name: str, prompt: str, repo: Path, work: Path, env: dict, claude: str, proxy: Proxy, sock: Path,
             timeout: float, hidden: dict | None = None, variant: tuple[str, ...] = (), scored: bool = True,
             read_only: bool = False) -> dict:
    """One `claude -p` in repo. hidden: an E2E-2 task, checked by its hidden tests; otherwise E2E-1's check_task.
    A timeout is a failure in both. scored=False (N5 G564): the session only, no check of either kind: success is
    None, for a caller that judges the tree itself. read_only: the box binds repo read-only and the client runs in its
    plan mode with no mutating tool (N5 G622 b)."""
    proxy.task = name
    strace_log = work / f"strace_{name}.log"
    t0 = time.monotonic()
    boxed = sandbox_cmd(repo, Path(env["HOME"]), strace_log, claude, proxy.port, sock, "short" in variant,
                        read_only=read_only, build="build" in variant)
    p = subprocess.Popen(boxed + claude_cmd(claude, prompt, strace_log, variant, read_only), cwd=repo,
                         env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                         start_new_session=True)  # no stdin: claude -p otherwise waits 3 s for piped input (G377)
    timed_out = False
    try:
        out, err = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        os.killpg(p.pid, signal.SIGTERM)
        try:
            out, err = p.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            out, err = p.communicate()
    wall = time.monotonic() - t0
    with proxy.lock:  # a request the killed client left in flight finishes before the next task starts
        pass
    (work / f"claude_{name}.out").write_text(out or "")
    (work / f"claude_{name}.err").write_text(err or "")
    try:
        res = json.loads(out) if out and out.strip() else {}
    except ValueError:
        res = {"unparsed": snippet(out)}
    turns = [t for t in proxy.turns if t["task"] == name]
    tool_uses = [u for t in turns for u in t["tool_uses"]]
    ok: bool | None
    if timed_out:
        ok, why = False, "timeout"
    elif not scored:
        ok, why = None, "not scored"
    elif hidden is not None:
        ok, why = check_hidden(hidden, repo)
    else:
        ok, why = check_task(name, repo, str(res.get("result", "")), tool_uses)
    bad = connects_outside_loopback(strace_log.read_text() if strace_log.exists() else "")
    keep = ("result", "num_turns", "is_error", "subtype", "duration_ms", "duration_api_ms", "permission_denials",
            "stop_reason", "usage")
    return {"name": name, "prompt": prompt, "success": ok, "why": why, "timeout": timed_out, "wall_s": round(wall, 1),
            "rc": p.returncode, "claude": {k: res[k] for k in keep if k in res}, "claude_stderr": snippet(err or ""),
            "outside_connects": bad, "strace_present": strace_log.exists(), "turns": turns}


def find_claude() -> str:
    """The client's real path; the tools a row needs are on PATH or the row does not start."""
    claude = shutil.which("claude")
    if not claude or not shutil.which("strace") or not shutil.which("bwrap"):
        raise SystemExit("needs claude, strace and bwrap on PATH")
    return os.path.realpath(claude)


class Stack:
    """What one row's sessions run against, from bring-up to teardown: the local server, the recording proxy and the
    relay socket. peak_vram_mib and server_rc are set at teardown (server_rc not None: the server had exited by itself
    before it was stopped). A plain class: the tests load this file by path, outside sys.modules."""

    def __init__(self, engine: str, work: Path, claude: str, server: subprocess.Popen, cmd: list[str], log: Path,
                 load_s: float, proxy: Proxy, sock: Path) -> None:
        self.engine, self.work, self.claude, self.server, self.cmd, self.log = engine, work, claude, server, cmd, log
        self.load_s, self.proxy, self.sock = load_s, proxy, sock
        self.peak_vram_mib: int | None = None
        self.server_rc: int | None = None
        self.vram: Any = None  # the device-memory sampler (VramSampler; None for the fake engine)
        self.image: dict[str, Any] | None = None  # the server image checked after start (kat: running_is_configured)

    def env(self, home: Path, variant: tuple[str, ...] = ()) -> dict[str, str]:
        return {**claude_env(home, self.proxy.port, max_len(self.engine)), **variant_env(variant)}

    def session(self, name: str, prompt: str, repo: Path, env: dict, timeout: float, hidden: dict | None = None,
                variant: tuple[str, ...] = (), scored: bool = True, read_only: bool = False) -> dict:
        return run_task(name, prompt, repo, self.work, env, self.claude, self.proxy, self.sock, timeout, hidden, variant,
                        scored, read_only)


@contextlib.contextmanager
def stack(engine: str, work: Path, fake_text: str, claude: str, thinking: str = "off") -> Iterator[Stack]:
    """The bring-up and the teardown of a row (N5 G564: one definition, shared with the search loop). Every step after
    the server's start is under its teardown: one that fails stops the server as well. server_rc is the server's own
    exit, looked for when the teardown starts and again just before the server is stopped. thinking: the KAT server's
    setting (start_server)."""
    port = free_port()
    t_load = time.monotonic()
    server, cmd, slog = start_server(engine, work, port, fake_text, thinking=thinking)
    image = IMAGES.pop(server.pid, None)
    load_s = time.monotonic() - t_load
    changed: str | None = None
    proxy: Proxy | None = None
    unix: Any = None
    vram: Any = None
    sock: Path | None = None
    st: Stack | None = None
    try:
        proxy = Proxy(port, work / "raw_turns.jsonl")
        shutil.copy(Path(__file__).with_name("net_relay.py"), work / "net_relay.py")  # the repo is under /home: hidden in the sandbox
        sock = Path(tempfile.mkdtemp(prefix="e2e1-"))
        unix = beside("net_relay").serve_unix(str(sock / "proxy.sock"), proxy.port)
        vram = VramSampler() if engine not in ("fake", "claude") else None
        st = Stack(engine, work, claude, server, cmd, slog, load_s, proxy, sock)
        st.vram, st.image = vram, image
        yield st
    finally:
        try:
            rc, peak = server.poll(), None
            try:
                peak = vram.close() if vram else None
                if unix is not None:
                    unix.close()
                if sock is not None:
                    shutil.rmtree(sock, ignore_errors=True)
                if proxy is not None:
                    proxy.close()
            finally:
                if rc is None:  # an exit while the steps above ran: the last look before the server is stopped
                    rc = server.poll()
                if st is not None:
                    st.server_rc, st.peak_vram_mib = rc, peak
                    changed = image_problem(server, st.image)  # still the image the record names (Codex round 2)
        finally:
            stop_server(server)
    if changed:
        raise SystemExit(f"the running server is no longer the image checked at start ({changed}): the row is refused")


NOTES_HEAD = "The behaviours required, all of them:"


def task_notes(plan: list, notes: Path | None, suite: str) -> tuple[list, dict[str, str]]:
    """The plan with each task's notes file added to its prompt, and the sha256 of each file used (G789)."""
    if notes is None:
        return plan, {}
    if suite == "heldout":
        raise SystemExit("--task-notes is a diagnostic of the development sets: refused on the held-out suite")
    texts = {n: (notes / f"{n}.txt").read_text() for n, *_ in plan if (notes / f"{n}.txt").is_file()}
    if not texts:
        raise SystemExit(f"--task-notes: no NAME.txt of a planned task in {notes}")
    return ([(n, f"{p}\n\n{NOTES_HEAD}\n{texts[n].strip()}" if n in texts else p, *rest) for n, p, *rest in plan],
            {n: hashlib.sha256(x.encode()).hexdigest() for n, x in texts.items()})


# G790: the same list written by the model itself before the task's session, to the engine the session uses, in a
# fresh context (no tools, no system text). The writer is the measured one, n37/t0_units/gen5.py (29 and 28 of 32
# against 25, 26, 25), kept byte for byte so the rows compare: the rig numbers the source's units (the request's
# sentences, then those of the files' comments and docstrings: Pygments tokens, never code), the model answers every
# unit with REQ / NONE / UNCLEAR records in one greedy generation, the unanswered units are asked once more, and a
# record with a number or an error name the source does not hold is set aside.
SELF_LIST_ASK = """Extract required behavior from the source units.

The code is buggy. Describe intended behavior, not current behavior.

Rules:
1. Read every unit.
2. Handle units in order.
3. Output one REQ for each distinct required behavior.
4. Use multiple REQ lines when one unit requires several behaviors.
5. Include behaviors that may already work.
6. Preserve conditions, values, exceptions, order, and tie rules.
7. Use only facts supported by the unit and its context line.
8. Do not invent edge cases or expected results.
9. For a description of the present bug, output NONE unless it explicitly states the intended result.
10. For context or titles, output NONE.
11. For ambiguous intended behavior, output UNCLEAR.
12. Keep each REQ short. Maximum 24 words. Name the function it is about.
13. Do not suggest fixes, algorithms, or code changes.

Output exactly one record per line:

UNIT ID TYPE TEXT

TYPE is REQ, NONE, or UNCLEAR. For NONE, leave TEXT empty. Use the given unit ID.
Do not output headings, explanations, or markdown.

Example:

Source:
U1: Empty input returns zero.
U2: Currently negative numbers return zero, which is wrong.
U3: Negative numbers must raise ValueError.
U4: This module processes user input.
U5: Results are sorted ascending; ties retain input order.

Output:
UNIT U1 REQ total: empty input returns zero.
UNIT U2 NONE
UNIT U3 REQ total: negative numbers raise ValueError.
UNIT U4 NONE
UNIT U5 REQ total: results are sorted ascending.
UNIT U5 REQ total: equal values retain their input order.

SOURCE UNITS:
%s"""
SELF_LIST_MAX_TOKENS = 2500  # the measured form's, per request
SELF_LIST_MAX_CHARS = 60_000  # a stated bound on the joined files: a larger task is refused at the start
SELF_LIST_TIMEOUT_S = 900  # the measured form's, per request; outside the task's own limit
MAX_UNITS = 32  # the measured form's: the units after it are not asked (the record's `cut` counts them)
LEAD = re.compile(r"""^\s*(?:[rRuUbBfF]{0,2}(?:\"\"\"|''')|/\*+!?|\*+/|//+!?|#+!?|\*+|--)\s?""")
TAIL = re.compile(r"""\s*(?:\"\"\"|'''|\*+/)\s*$""")
END = re.compile(r"""(?<=[.!?])\s+(?=[A-Z`"'(\[])""")
ITEM = re.compile(r"^(?:[-*+]|\d+[.)])\s+")
REC = re.compile(r"^\W*UNIT\W+(U\d+)\W+(REQ|NONE|UNCLEAR)\b[\s:|-]*(.*)$")
FAULT = re.compile(r"\bis (?:incorrect|wrong|broken)\b|\b(?:according to|described in|as) (?:its |the )?(?:module )?docstring", re.I)
LITERAL = re.compile(r"""-?\d+|"[^"]*"|'[^']*'|`[^`]*`|\w+\([^)]*\)""")
FACT = re.compile(r"-?\d+(?:\.\d+)?|\b[A-Z][A-Za-z]*(?:Error|Exception)\b")


def sentences(text: str) -> list[str]:
    """Sentences of a passage; a break inside brackets or backticks is not one (a conservative splitter)."""
    out: list[str] = []
    cur = ""
    parts = END.split(" ".join(text.split()))
    for i, piece in enumerate(parts):
        cur = f"{cur} {piece}".strip()
        depth = sum(cur.count(a) - cur.count(b) for a, b in ("()", "[]", "{}"))
        if i == len(parts) - 1 or (depth <= 0 and cur.count("`") % 2 == 0):
            out.append(cur)
            cur = ""
    return [s for s in out if len(s) > 3]


def passages(name: str, text: str) -> list[tuple[str, str]]:
    """(context line, prose) for each run of comment or docstring tokens; the whole text when no lexer knows the file."""
    from pygments.lexers import get_lexer_for_filename  # the only use: refuse_self_list refuses a run without it
    from pygments.token import Comment, String
    from pygments.util import ClassNotFound
    try:
        lexer = get_lexer_for_filename(name)
    except ClassNotFound:
        return [("", text)]
    segs: list[list] = []  # [is prose, text], alternating
    for kind, val in lexer.get_tokens(text):
        prose = kind in Comment or kind in String.Doc
        if segs and (segs[-1][0] == prose or (segs[-1][0] and not val.strip())):
            segs[-1][1] += val
        else:
            segs.append([prose, val])
    out = []
    for i, (prose, val) in enumerate(segs):
        if not prose:
            continue
        before = [ln for ln in (segs[i - 1][1] if i else "").splitlines() if ln.strip()]
        after = [ln for ln in (segs[i + 1][1] if i + 1 < len(segs) else "").splitlines() if ln.strip()]
        ctx = before[-1] if before and before[-1].rstrip().endswith(":") else (after[0] if after else "")
        block: list[str] = []  # a blank line or a list item starts a new block
        for ln in [*(TAIL.sub("", LEAD.sub("", x)).strip() for x in val.splitlines()), ""]:
            if (not ln or ITEM.match(ln)) and block:
                out.append((ctx.strip()[:120], " ".join(block)))
                block = []
            if ln:
                block.append(ITEM.sub("", ln))
    return out


def units(t: Mapping[str, Any]) -> list[dict]:
    """A task's numbered units: the request's sentences, then those of each file's passages, in the files' order."""
    us = [{"kind": "request", "ctx": "", "text": s} for s in sentences(t["prompt"])]
    for name, text in t["files"].items():
        for ctx, body in passages(name, text):
            us += [{"kind": name, "ctx": ctx, "text": s} for s in sentences(body)]
    for i, u in enumerate(us, 1):
        u["id"] = f"U{i}"
    return us


def shown(us: list[dict]) -> str:
    """The units as the model reads them: a `[source] context line` head where either changes, then `ID: text`."""
    out: list[str] = []
    last = None
    for u in us:
        if (u["kind"], u["ctx"]) != last:
            last = (u["kind"], u["ctx"])
            out.append(f"[{u['kind']}] {u['ctx']}".rstrip())
        out.append(f"{u['id']}: {u['text']}")
    return "\n".join(out)


def records(text: str, us: list[dict], request: str) -> tuple[list[tuple[str, str]], list[str], set[str]]:
    """(unit, behaviour) kept; lines set aside; the units answered."""
    by = {u["id"]: u for u in us}
    whole = " ".join(f"{u['text']} {u['ctx']}" for u in us) + " " + request
    kept: list[tuple[str, str]] = []
    aside: list[str] = []
    seen: set[str] = set()
    for ln in text.splitlines():
        r = REC.match(ln)
        if not r:
            if ln.strip():
                aside.append(ln)
            continue
        uid = r[1] if r[1] in by else ""  # a drifted unit number: the line is checked against every unit
        seen.add(uid)
        if r[2] != "REQ" or not r[3].strip():
            continue
        if FAULT.search(r[3]):
            aside.append(ln)
            continue
        if uid and any(f not in f"{by[uid]['text']} {by[uid]['ctx']} {request}" for f in FACT.findall(r[3])):
            uid = ""  # the number is of another unit (the model's count slipped)
        if any(f not in whole for f in FACT.findall(r[3])):
            aside.append(ln)
            continue
        kept.append((uid, r[3].strip()))
    return kept, aside, seen


def listed(us: list[dict], kept: list[tuple[str, str]]) -> list[str]:
    """The lines for the coder, in source order; a unit whose values its lines dropped follows them word for word."""
    out: list[str] = []
    said = " ".join(x for _, x in kept)
    for u in us:
        out += [x for i, x in kept if i == u["id"]]
        if u["kind"] != "request" and any(v not in said for v in LITERAL.findall(u["text"])):  # unit numbers slip
            out.append("In the source's words: " + u["text"])
    out += [x for i, x in kept if not i]
    return list(dict.fromkeys(out))


def shipped(task: Mapping[str, Any]) -> str:
    """A task's files as shipped, joined (G790: the size --self-list bounds)."""
    return "\n\n".join(f"--- {n} ---\n{c}" for n, c in task["files"].items())


def refuse_self_list(engine: str, suite: str, notes: Path | None, plan: list) -> None:
    """--self-list's refusals, before anything runs (G790)."""
    if importlib.util.find_spec("pygments") is None:
        raise SystemExit("--self-list: refused, it needs Pygments to take the comments and docstrings of the files "
                         "(pip install pygments); there is no other splitter")
    if notes is not None:
        raise SystemExit("--self-list with --task-notes: refused, one list per prompt (the two forms are compared)")
    if suite not in SUITES:
        raise SystemExit(f"--self-list: refused on the suite {suite}, it is for the suites with tasks {tuple(SUITES)}")
    if engine == "claude":
        raise SystemExit("--self-list with --engine claude: refused, the reference engine passes on the client's "
                         "requests under the user's login, not a bare one")
    for name, _, _, task in plan:
        n = len(shipped(task))
        if n > SELF_LIST_MAX_CHARS:
            raise SystemExit(f"--self-list: task {name!r}: its files are {n:,} characters, over the bound of "
                             f"{SELF_LIST_MAX_CHARS:,}: refused")
        try:  # a file the splitter cannot take stops the run here, not after the tasks before it
            units(task)
        except Exception as e:
            raise SystemExit(f"--self-list: task {name!r}: its files cannot be split into units ({type(e).__name__}): refused") from e


def self_list(port: int, prompt: str, task: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    """The prompt with the model's own list (as task_notes joins a file's) and the task's `self_list` record (G790).
    One request for the first MAX_UNITS units, one more for those it left unanswered. Without a list (a failed
    request, no line kept) the prompt is returned as it is and `skipped` says why; a list cut by max_tokens is used
    as the measured form uses it (`stop` records it)."""
    us = units(task)
    cut, us = max(0, len(us) - MAX_UNITS), us[:MAX_UNITS]
    kept: list[tuple[str, str]] = []
    aside: list[str] = []
    seen: set[str] = set()
    texts: list[str] = []
    stops: list[Any] = []
    usage: list[Any] = []
    lines: list[str] = []
    t0 = time.monotonic()
    try:
        for again in (False, True):
            part = [u for u in us if u["id"] not in seen] if again else us
            if again and not part:
                break
            body = {"model": ALIAS, "max_tokens": SELF_LIST_MAX_TOKENS,
                    "messages": [{"role": "user", "content": SELF_LIST_ASK % shown(part)}]}
            rq = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/messages", json.dumps(body).encode(),
                {"x-api-key": KEY, "content-type": "application/json", "anthropic-version": "2023-06-01"})
            with urllib.request.urlopen(rq, timeout=SELF_LIST_TIMEOUT_S) as f:
                r = json.load(f)
            text, stop = "".join(b.get("text", "") for b in r["content"]), r["stop_reason"]
            texts.append(text)
            stops.append(stop)
            usage.append(r.get("usage"))
            k, a, s = records(text, part, task["prompt"])
            kept += k
            aside += a
            seen |= s
        lines = listed(us, kept)
        skipped = None if lines else "no line kept"
    except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError, AttributeError) as e:  # a cut body too
        skipped = f"request failed: {e!r}"
    rec = {"lines": len(lines), "list": lines, "units": len(us), "cut": cut, "kept": len(kept), "aside": len(aside),
           # as the measured form counts it: 0 once a record named a unit that is not there
           "unanswered": sum(u["id"] not in seen and "" not in seen for u in us), "calls": len(texts),
           "texts": texts, "stop": stops, "usage": usage, "wall_s": round(time.monotonic() - t0, 1), "skipped": skipped}
    notes = "".join(f"{i}. {x}\n" for i, x in enumerate(lines, 1))  # the measured form's NAME.txt
    return (prompt if skipped else f"{prompt}\n\n{NOTES_HEAD}\n{notes.strip()}"), rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--engine", choices=["fake", "7b", "30b", "llama30b", "kat", "claude"], required=True)
    r.add_argument("--thinking", choices=THINKING, default="off",
                   help="kat only: 'off' passes the server's --thinking off (the reference rows' setting; refused by "
                        "name if the server lacks the flag), 'client' leaves it to the request (N5 G621 c)")
    r.add_argument("--work", type=Path, required=True, help="throwaway directory (HOME, repo, raw logs)")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--fake-text", default="Done.")
    r.add_argument("--suite", choices=["e2e1", *SUITES], default="e2e1",
                   help="e2e1: five steps on one repo; e2e2: independent tasks judged by hidden tests (G371); "
                        "heldout: the held-out set, same shape, run for confirmation only (n37/heldout/README.md); "
                        "devset2: the second development set, other languages (n37/devset2/README.md)")
    r.add_argument("--tasks", default="", help="comma-separated task names (default: the whole suite)")
    r.add_argument("--task-timeout", type=float, default=0, help="seconds per task (default: 600 e2e1, 300 e2e2)")
    r.add_argument("--variant", default="", help=f"comma-separated, of {sorted(VARIANTS)} (G372; default: none)")
    r.add_argument("--task-notes", type=Path, help="a directory of NAME.txt: a task's file is added to its prompt "
                   "(G789: a diagnostic ceiling, never a product prompt; refused on the held-out suite)")
    r.add_argument("--self-list", action="store_true", help="before each task's session the model writes the list of "
                   "required behaviours itself from the numbered units of the request and the files' comments, in one "
                   "or two requests without tools, and it is added to the task's prompt (G790; needs Pygments; the "
                   "suites with tasks, not with --task-notes or --engine claude)")
    a = ap.parse_args()
    variant = parse_variant(a.variant)
    refuse_task_names(variant)
    claude = find_claude()
    if a.engine == "claude" and a.suite not in CLAUDE_SUITES:
        raise SystemExit(f"--engine claude sends the tasks to Anthropic's API: only the suites {CLAUDE_SUITES}")
    if a.work.exists():
        raise SystemExit(f"{a.work} exists: give a fresh throwaway directory")
    a.work.mkdir(parents=True)
    work, repo, home = a.work.resolve(), a.work.resolve() / "repo", a.work.resolve() / "home"
    suite = SUITES[a.suite]() if a.suite in SUITES else None
    if a.suite == "devset2":
        devset2_deps()  # refused before anything runs when the dependency directory is not the pinned one
    # (name, prompt, its repository, the E2E-2 task or None)
    # a task with a runner: its repository is a directory of the task's name (a C++ exercise's CMakeLists.txt names
    # the exercise after its directory, so the agent's own build needs it; with `short` the name is SHORT's, G751)
    plan = [(t["name"], t["prompt"], work / f"repo_{t['name']}" / (t["name"] if "check" in t else ""), t)
            for t in suite.TASKS] if suite else \
        [(n, p, repo, None) for n, p in TASKS]
    if a.tasks:
        unknown = set(a.tasks.split(",")) - {n for n, *_ in plan}
        if unknown:
            raise SystemExit(f"unknown tasks: {sorted(unknown)}")
        plan = [x for x in plan if x[0] in a.tasks.split(",")]
    if a.self_list:
        refuse_self_list(a.engine, a.suite, a.task_notes, plan)
    plan, noted = task_notes(plan, a.task_notes, a.suite)
    default_timeout = E2E2_TASK_TIMEOUT_S if suite else TASK_TIMEOUT_S
    timeout = a.task_timeout or default_timeout
    # a scaled task limit scales the run's (G377 b); every planned task can use its own limit and its hidden
    # tests' (G382)
    budget = max(RUN_BUDGET_S * max(1.0, timeout / default_timeout), len(plan) * (timeout + HIDDEN_TIMEOUT_S))
    if suite:
        for _, _, r_, t_ in plan:
            make_repo(r_, t_["files"] if t_ else None)
    else:
        make_repo(repo)
    SUBS[:] = path_subs(work)
    tasks: list[dict] = []
    with stack(a.engine, work, a.fake_text, claude, thinking=a.thinking) as st:
        env = st.env(home, variant)
        version = subprocess.run([claude, "--version"], capture_output=True, text=True, env=env).stdout.strip()
        t_run = time.monotonic()
        stopped, listing = False, 0.0  # listing: the seconds the lists took (G790), outside the run's budget too
        for name, prompt, task_repo, hidden in plan:
            if stopped:  # every planned task is in the record: the completion rate is over the whole plan
                tasks.append({"name": name, "skipped": "the run stopped"})
                continue
            left = budget - (time.monotonic() - t_run - listing)
            if left <= 60:
                tasks.append({"name": name, "skipped": "run budget spent"})
                continue
            own = None
            if a.self_list and hidden is not None:  # G790: asked of the engine itself, not through the proxy
                prompt, own = self_list(st.proxy.backend, prompt, hidden)
                listing += own["wall_s"]
                print(f"e2e1: {name}: own list {own['lines']} lines of {own['units']} units ({own['cut']} cut, "
                      f"{own['aside']} set aside, {own['calls']} requests), {own['wall_s']} s"
                      + (f", not used ({own['skipped']})" if own["skipped"] else ""), flush=True)
            t = st.session(name, prompt, task_repo, env, min(timeout, left), hidden, variant)
            if own is not None:
                t["self_list"] = own
            tasks.append(t)
            print(f"e2e1: {name}: success {t['success']} ({t['why']}), {len(t['turns'])} turns, {t['wall_s']} s",
                  flush=True)
            if t["outside_connects"] or not t["strace_present"]:
                print("e2e1: STOP: claude connected outside loopback (or no strace log)", t["outside_connects"],
                      flush=True)
                stopped = True
    cmd, proxy, peak, load_s = st.cmd, st.proxy, st.peak_vram_mib, st.load_s
    stderr = st.log.read_text()
    startup = next((ln.split("startup ", 1)[1] for ln in stderr.splitlines() if "carthage-server: startup " in ln), None)
    shutdown = next((ln.split("shutdown ", 1)[1] for ln in stderr.splitlines() if "carthage-server: shutdown " in ln), None)
    model = model_file(a.engine)
    digest = model_digest(model) if model else None
    first = next((json.loads(ln) for ln in (work / "raw_turns.jsonl").read_text().splitlines()), {}) \
        if (work / "raw_turns.jsonl").exists() else {}
    system = scrub(json.dumps((first.get("request") or {}).get("system"), sort_keys=True), SUBS)
    lists = [t["self_list"] for t in tasks if "self_list" in t]  # G790: the lists asked for; used = joined to the prompt
    own_lists = {"on": a.self_list, "used": sum(not x["skipped"] for x in lists), "skipped": sum(bool(x["skipped"]) for x in lists)}
    record = {
        "format": "carthage-e2e1/1", "engine": a.engine, "claude_version": version,
        "suite": a.suite, "suite_sha256": suite.SUITE_SHA256 if suite else None, "variant": list(variant), "task_notes": noted, "self_list": own_lists, "sandbox": "bwrap, own network namespace",
        "score": score(tasks, continuity_of(suite, [n for n, *_ in plan])),
        "peak_vram_mib": peak, "task_timeout_s": timeout,
        # reproducibility (G371): the weights' bytes and the first request's system prompt (local paths scrubbed)
        "model_file": model.name if model else None, "model_bytes": model.stat().st_size if model else None,
        "model_sha256": digest["sha256"] if digest else None, "model_digest": digest,
        "thinking": a.thinking if a.engine == "kat" else None,
        "system_prompt_sha256": hashlib.sha256(system.encode()).hexdigest() if first else None,
        "pinned_date": PINNED_DATE, "server_cmd": cmd, "server_binary": server_identity(st)[0].name,
        "server_sha256": server_identity(st)[1],
        "server_startup": json.loads(startup) if startup else None, "server_load_s": round(load_s, 1),
        "server_shutdown": json.loads(shutdown) if shutdown else None,  # G398: the KV's growths over the row
        "server_rejection_lines": [ln for ln in stderr.splitlines() if "tool call rejected" in ln],
        "server_stderr_tail": stderr.splitlines()[-40:],
        "claude_flags": (lambda c: c[c.index("claude"):])(claude_cmd("claude", "<prompt>", Path("<strace.log>"), variant)),
        "claude_env": {k: v for k, v in env.items() if k not in ("PATH", "LANG", "TERM")},
        "server_counters_end": end_counters(proxy.metrics_end),  # G763: what a decision rule may name
        "proxy_requests": proxy.requests, "proxy_failures": proxy.failures,
        "tasks": tasks, "summary": [summarize(t) for t in tasks if "turns" in t],
    }
    if a.self_list:
        record["self_list_note"] = "end-of-run server counters and peak VRAM include the list requests"
        record["self_list_pygments"] = importlib.metadata.version("pygments")  # its tokens decide the units
    record = scrub(record, SUBS)
    text = json.dumps(record, indent=1)
    found = leaks(text, leak_needles(work))
    if found:
        raise SystemExit(f"refusing to write {a.out}: it still contains {found}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(text + "\n")
    st = record["server_startup"] or {}
    if st.get("expert_cache_blocks") is not None:  # G422: the figure two rows' timings are compared at
        print(f"e2e1: expert cache {st['expert_cache_blocks']} blocks at load, {st.get('device_before_load_mib')} MiB of "
              "device memory in use before it")
    if a.self_list:
        print(f"e2e1: own lists: {own_lists['used']} used, {own_lists['skipped']} not used, {round(listing, 1)} s")
    print(f"e2e1: wrote {a.out}")


if __name__ == "__main__":
    main()

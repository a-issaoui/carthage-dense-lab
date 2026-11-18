#!/usr/bin/env python3
"""E2E-1 (research/n5/results/claude_backend/design.md section 4): Claude Code (`claude -p`) driving
build/carthage-server's native POST /v1/messages on a 5-task script in a throwaway git repo.

    python3 tools/measuring_lock.py run -- python3 research/n5/results/claude_backend/e2e1/e2e1.py run \
        --engine 7b|30b --work DIR --out research/n5/results/claude_backend/e2e1/run_7b.json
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
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import signal
import socket
import subprocess
import tempfile
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from collections.abc import Iterator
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


def make_repo(repo: Path, files: dict[str, str] | None = None) -> None:
    """The throwaway project, one commit. E2E-1's: four files, test_mul fails (mul adds)."""
    repo.mkdir(parents=True)
    for name, text in (FILES if files is None else files).items():
        (repo / name).write_text(text)
    git = ["git", "-c", "user.name=e2e1", "-c", "user.email=e2e1@example.invalid", "-c", "commit.gpgsign=false"]
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=repo, check=True)
    subprocess.run([*git, "add", "."], cwd=repo, check=True)
    subprocess.run([*git, "commit", "-q", "-m", "init"], cwd=repo, check=True)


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
                          "tool_results": [{"is_error": bool(r.get("is_error")),
                                            "content": snippet(r.get("content"))} for r in results]}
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


# runs in the task's repository; the last stdout line is "<nonce> <tests run> <not passed>", the nonce read from
# stdin only after the run: code under test that ends the interpreter early (os._exit(0)) leaves no such line.
# The tests run the repository's code in this same interpreter: this guards against accidents, not against code
# written to forge unittest's result (a model that attacks its judge is outside this harness's scope: G371)
HIDDEN_RUNNER = """import sys, unittest
suite = unittest.defaultTestLoader.discover(".", pattern="test_hidden_*.py")
r = unittest.TextTestRunner(stream=sys.stderr, verbosity=0).run(suite)
print(sys.stdin.readline().strip(), r.testsRun, len(r.failures) + len(r.errors) + len(r.unexpectedSuccesses), flush=True)
"""


HIDDEN = (Path("/home"), Path("/run"), Path("/tmp"), Path("/var"))  # replaced by empty mounts in every box
# N5 G563: what no box may show, checked on every box's mount list: the task set (hidden tests and solutions in clear);
# a caller adds its own (the records, the scoring set). MOUNT_LOG: the mount list of every box built, for the record.
PROTECTED: list[Path] = [Path(__file__).resolve().with_name("e2e2_tasks.py")]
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
    empty in-memory mounts private to the command (so the host's pathname sockets there are out of reach too), the PID and network namespaces are its own (no host service, loopback
    included). rw / ro: the only host paths bound back writable / readable over the hidden ones; at: binds at another
    path in the box (mode, host path, path in the box). A mount list that shows a PROTECTED path is refused."""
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


def check_hidden(task: dict, repo: Path) -> tuple[bool, str]:
    """Success of an E2E-2 task: its hidden tests, written now (whatever the agent left under their names is
    replaced, stray test_hidden_* entries are removed), all run and pass; a file listed with None is byte-identical
    to the original."""
    for name, text in task["hidden"].items():
        if text is None and (not (repo / name).is_file() or (repo / name).read_bytes() != task["files"][name].encode()):
            return False, f"{name} was edited"
    for f in repo.glob("test_hidden_*"):
        if f.is_dir() and not f.is_symlink():
            shutil.rmtree(f)
        else:
            f.unlink()
    for name, text in task["hidden"].items():
        if text is not None:
            (repo / name).write_text(text)
    shutil.rmtree(repo / "__pycache__", ignore_errors=True)
    want = sum(len(re.findall(r"^    def test_", text, re.M)) for text in task["hidden"].values() if text is not None)
    nonce = os.urandom(16).hex()
    try:
        # boxed: the hidden tests import the agent's code (Codex G372 r4 #1)
        r = subprocess.run([*box([repo], [Path(sys.base_prefix), Path(sys.prefix)]), sys.executable, "-I", "-B", "-c", HIDDEN_RUNNER],
                           cwd=repo, capture_output=True, text=True, input=nonce + "\n", timeout=HIDDEN_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return False, f"{HIDDEN_TIMED_OUT} {HIDDEN_TIMEOUT_S} s"
    last = (r.stdout.strip().splitlines() or [""])[-1].split()
    if len(last) != 3 or last[0] != nonce:
        return False, f"hidden tests: the run did not finish (rc {r.returncode})"
    return last[1:] == [str(want), "0"], f"hidden tests: {last[1]} of {want} ran, {last[2]} not passed"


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
            after = self.metrics()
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
    return {"30b": MAX_LEN_30B, "llama30b": MAX_LEN_LLAMA30B}.get(engine, MAX_LEN_7B)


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


def start_server(engine: str, work: Path, port: int, fake_text: str) -> tuple[subprocess.Popen, list[str], Path]:
    keyfile = work / "key"
    keyfile.write_text(KEY + "\n")
    os.chmod(keyfile, 0o600)
    common = ["--model-dir", str(TOKDIR), "--api-key-file", str(keyfile), "--port", str(port), "--model-id", MODEL_ID,
              "--model-alias", ALIAS, "--rate-per-minute", "0", "--max-tokens-cap", str(MAX_TOKENS_CAP)]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CARTHAGE_", "ANTHROPIC_"))}
    if engine == "fake":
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
# G390 (the failing-task review of queues n32t / n32u): two turns lost to the tools, stated as facts, no instruction.
HINT = "A python3 -c command must be a single line with no # comments. pytest is not installed."
# G461 (the transcript study of queue n34a's kat_off): 'nohdr' removes the client's per-conversation first system
# block (a billing header whose suffix differs per prompt, so no prefix is shared across tasks); 'nodesc' drops the
# Bash description nobody reads (7.0% of kat_off's output characters).
NODESC = "Never fill the description field of a Bash call."
VARIANT_ENV = {"nohdr": {"CLAUDE_CODE_ATTRIBUTION_HEADER": "0"}}
VARIANTS = {"run": ["Bash(python3:*)", "Bash(python:*)"], "terse": TERSE, "short": None,
            "open": OPEN, "edits": EDITS, "check": CHECK, "free": None, "verify": VERIFY, "hint": HINT,
            "nohdr": None, "nodesc": NODESC}


def variant_env(variant: tuple[str, ...]) -> dict[str, str]:
    """The environment a variant adds to the client's."""
    return {k: v for n in variant for k, v in VARIANT_ENV.get(n, {}).items()}


CLIENT_FLAGS = ["--bare", "--tools", "Bash,Read,Edit"]  # the measured client (shared with tools/claude_code.py)


def parse_variant(text: str) -> tuple[str, ...]:
    names = tuple(sorted({x for x in text.split(",") if x}))
    if set(names) - set(VARIANTS):
        raise SystemExit(f"unknown variants: {sorted(set(names) - set(VARIANTS))}")
    return names


def claude_cmd(claude: str, prompt: str, strace_log: Path, variant: tuple[str, ...] = ()) -> list[str]:
    allowed = ["--permission-mode", "acceptEdits", "--allowedTools", *ALLOWED,
               *(VARIANTS["run"] if "run" in variant else [])]
    text = " ".join(v for v in (VARIANTS[n] for n in variant) if isinstance(v, str))
    return ["strace", "-f", "-qq", "-e", "trace=connect", "-e", "signal=none", "-o", str(strace_log), claude, "-p",
            prompt, *CLIENT_FLAGS, "--output-format", "json",
            *(["--permission-mode", "bypassPermissions"] if {"open", "free"} & set(variant) else allowed),
            "--system-prompt-snapshot", "on", "--no-session-persistence",
            *(["--append-system-prompt", text] if text else [])]


def sandbox_cmd(repo: Path, home: Path, strace_log: Path, claude: str, port: int, sock: Path,
                short: bool = False) -> list[str]:
    """The agent's box (G372, Codex r1-r4): its tools execute code (pytest, python3 with 'run'). Writable: its HOME,
    this task's repository and its strace log, nothing else (not the other tasks' repositories). The one route out of
    its network namespace is net_relay.py: 127.0.0.1:port inside -> the Unix socket in sock (a short path: sun_path
    holds 108 bytes) -> the harness's proxy. short: the repository is bound at SHORT only, and the agent starts there."""
    if short and (Path(*repo.resolve().parts[:2]) not in HIDDEN or repo.resolve().is_relative_to(home.resolve())
                  or any(p.resolve().is_relative_to(SHORT) for p in (repo, home, strace_log))):
        # the read-only host bind, or the home bind, would still show it under its long path; SHORT would cover the rest
        raise SystemExit(f"--variant short: the repository must be under one of {sorted(map(str, HIDDEN))}, outside "
                         f"HOME, and the work directory outside {SHORT}")
    relay = strace_log.with_name("net_relay.py")
    strace_log.touch()
    at: list[tuple[str, Path, str]] = [("rw", repo, SHORT)] if short else []
    return [*box([home, strace_log] if short else [home, repo, strace_log], [Path(claude), relay],
                 [*at, ("ro", sock, "/tmp/e2e1")]), *(["--chdir", SHORT] if short else []),
            "python3", "-I", str(relay), str(port), "/tmp/e2e1/proxy.sock"]


def run_task(name: str, prompt: str, repo: Path, work: Path, env: dict, claude: str, proxy: Proxy, sock: Path,
             timeout: float, hidden: dict | None = None, variant: tuple[str, ...] = (), scored: bool = True) -> dict:
    """One `claude -p` in repo. hidden: an E2E-2 task, checked by its hidden tests; otherwise E2E-1's check_task.
    A timeout is a failure in both. scored=False (N5 G564): the session only, no check of either kind: success is
    None, for a caller that judges the tree itself."""
    proxy.task = name
    strace_log = work / f"strace_{name}.log"
    t0 = time.monotonic()
    boxed = sandbox_cmd(repo, Path(env["HOME"]), strace_log, claude, proxy.port, sock, "short" in variant)
    p = subprocess.Popen(boxed + claude_cmd(claude, prompt, strace_log, variant), cwd=repo,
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

    def env(self, home: Path, variant: tuple[str, ...] = ()) -> dict[str, str]:
        return {**claude_env(home, self.proxy.port, max_len(self.engine)), **variant_env(variant)}

    def session(self, name: str, prompt: str, repo: Path, env: dict, timeout: float, hidden: dict | None = None,
                variant: tuple[str, ...] = (), scored: bool = True) -> dict:
        return run_task(name, prompt, repo, self.work, env, self.claude, self.proxy, self.sock, timeout, hidden, variant,
                        scored)


@contextlib.contextmanager
def stack(engine: str, work: Path, fake_text: str, claude: str) -> Iterator[Stack]:
    """The bring-up and the teardown of a row (N5 G564: one definition, shared with the search loop). Every step after
    the server's start is under its teardown: one that fails stops the server as well. server_rc is the server's own
    exit, looked for when the teardown starts and again just before the server is stopped."""
    port = free_port()
    t_load = time.monotonic()
    server, cmd, slog = start_server(engine, work, port, fake_text)
    load_s = time.monotonic() - t_load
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
        vram = VramSampler() if engine != "fake" else None
        st = Stack(engine, work, claude, server, cmd, slog, load_s, proxy, sock)
        st.vram = vram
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
        finally:
            stop_server(server)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--engine", choices=["fake", "7b", "30b", "llama30b"], required=True)
    r.add_argument("--work", type=Path, required=True, help="throwaway directory (HOME, repo, raw logs)")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--fake-text", default="Done.")
    r.add_argument("--suite", choices=["e2e1", "e2e2"], default="e2e1",
                   help="e2e1: five steps on one repo; e2e2: independent tasks judged by hidden tests (G371)")
    r.add_argument("--tasks", default="", help="comma-separated task names (default: the whole suite)")
    r.add_argument("--task-timeout", type=float, default=0, help="seconds per task (default: 600 e2e1, 300 e2e2)")
    r.add_argument("--variant", default="", help=f"comma-separated, of {sorted(VARIANTS)} (G372; default: none)")
    a = ap.parse_args()
    variant = parse_variant(a.variant)
    claude = find_claude()
    if a.work.exists():
        raise SystemExit(f"{a.work} exists: give a fresh throwaway directory")
    a.work.mkdir(parents=True)
    work, repo, home = a.work.resolve(), a.work.resolve() / "repo", a.work.resolve() / "home"
    suite = e2e2_tasks() if a.suite == "e2e2" else None
    # (name, prompt, its repository, the E2E-2 task or None)
    plan = [(t["name"], t["prompt"], work / f"repo_{t['name']}", t) for t in suite.TASKS] if suite else \
        [(n, p, repo, None) for n, p in TASKS]
    if a.tasks:
        unknown = set(a.tasks.split(",")) - {n for n, *_ in plan}
        if unknown:
            raise SystemExit(f"unknown tasks: {sorted(unknown)}")
        plan = [x for x in plan if x[0] in a.tasks.split(",")]
    default_timeout = E2E2_TASK_TIMEOUT_S if suite else TASK_TIMEOUT_S
    timeout = a.task_timeout or default_timeout
    # a scaled task limit scales the run's (G377 b); every planned task can use its own limit and its hidden
    # tests' (G382)
    budget = max(RUN_BUDGET_S * max(1.0, timeout / default_timeout), len(plan) * (timeout + HIDDEN_TIMEOUT_S))
    if suite:
        for _, _, r_, t_ in plan:
            make_repo(r_, t_["files"])
    else:
        make_repo(repo)
    SUBS[:] = sorted([(str(work), "<work>"), (str(ROOT), "<repo-root>"), (str(Path.home()), "<home>"),
                      (Path.home().name, "<user>")], key=lambda x: -len(x[0]))
    tasks: list[dict] = []
    with stack(a.engine, work, a.fake_text, claude) as st:
        env = st.env(home, variant)
        version = subprocess.run([claude, "--version"], capture_output=True, text=True, env=env).stdout.strip()
        t_run = time.monotonic()
        stopped = False
        for name, prompt, task_repo, hidden in plan:
            if stopped:  # every planned task is in the record: the completion rate is over the whole plan
                tasks.append({"name": name, "skipped": "the run stopped"})
                continue
            left = budget - (time.monotonic() - t_run)
            if left <= 60:
                tasks.append({"name": name, "skipped": "run budget spent"})
                continue
            t = st.session(name, prompt, task_repo, env, min(timeout, left), hidden, variant)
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
    model = {"30b": CBIN_30B, "7b": CBIN, "llama30b": GGUF_30B}.get(a.engine)
    first = next((json.loads(ln) for ln in (work / "raw_turns.jsonl").read_text().splitlines()), {}) \
        if (work / "raw_turns.jsonl").exists() else {}
    system = scrub(json.dumps((first.get("request") or {}).get("system"), sort_keys=True), SUBS)
    record = {
        "format": "carthage-e2e1/1", "engine": a.engine, "claude_version": version,
        "suite": a.suite, "suite_sha256": suite.SUITE_SHA256 if suite else None, "variant": list(variant), "sandbox": "bwrap, own network namespace",
        "score": score(tasks, continuity_of(suite, [n for n, *_ in plan])),
        "peak_vram_mib": peak, "task_timeout_s": timeout,
        # reproducibility (G371): the weights' bytes and the first request's system prompt (local paths scrubbed)
        "model_file": model.name if model else None, "model_bytes": model.stat().st_size if model else None,
        "model_sha256": file_sha256(model) if model else None,
        "system_prompt_sha256": hashlib.sha256(system.encode()).hexdigest() if first else None,
        "pinned_date": PINNED_DATE, "server_cmd": cmd, "server_sha256": subprocess.run(["sha256sum", cmd[3] if cmd[0] == "setpriv" else cmd[0]], capture_output=True,
                                                           text=True).stdout.split()[0],
        "server_startup": json.loads(startup) if startup else None, "server_load_s": round(load_s, 1),
        "server_shutdown": json.loads(shutdown) if shutdown else None,  # G398: the KV's growths over the row
        "server_rejection_lines": [ln for ln in stderr.splitlines() if "tool call rejected" in ln],
        "server_stderr_tail": stderr.splitlines()[-40:],
        "claude_flags": claude_cmd("claude", "<prompt>", Path("<strace.log>"), variant)[9:],
        "claude_env": {k: v for k, v in env.items() if k not in ("PATH", "LANG", "TERM")},
        "proxy_requests": proxy.requests, "proxy_failures": proxy.failures,
        "tasks": tasks, "summary": [summarize(t) for t in tasks if "turns" in t],
    }
    record = scrub(record, SUBS)
    text = json.dumps(record, indent=1)
    found = leaks(text, [str(Path.home()), Path.home().name, os.environ.get("USER", ""), str(work.parent)])
    if found:
        raise SystemExit(f"refusing to write {a.out}: it still contains {found}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(text + "\n")
    st = record["server_startup"] or {}
    if st.get("expert_cache_blocks") is not None:  # G422: the figure two rows' timings are compared at
        print(f"e2e1: expert cache {st['expert_cache_blocks']} blocks at load, {st.get('device_before_load_mib')} MiB of "
              "device memory in use before it")
    print(f"e2e1: wrote {a.out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Client-side trace of Claude Code against a scripted fake Anthropic server (no engine, no GPU).

One scenario per call: a fresh work directory, the E2E harness's own environment, command and box
(research/n5/results/claude_backend/e2e1/e2e1.py: claude_env, claude_cmd, sandbox_cmd, make_repo, net_relay), and a
fake /v1/messages that answers from a script and records every request. What the client sends, when, and how it reacts
to a limit, a silent stream or a scaled usage is read from <work>/trace.json.

  python3 tools/cc_trace.py NAME --work DIR [--env K=V ...] [--unset K ...] [--turns N] [--file-kb N] [--png-kb N]
                            [--limit TOKENS] [--overflow-msg TEXT] [--usage-scale X] [--usage-out N]
                            [--first-byte-s S] [--ping-s S] [--timeout S] [--window N] [--prompt TEXT] [--text-only]
                            [--flags "..."] [--no-bare] [--script STEPS] [--unseed-key] [--stale-login] [--scrub-out DIR]
  python3 tools/cc_trace.py NAME --work DIR --scrub-only --scrub-out DIR     scrub an existing <work>/trace.json

The fake's script: while the request carries the Read tool it asks for the next data file (--turns times), then says
"Done."; a request whose last message asks for a <summary> block (the client's compaction) gets one; a request above
--limit estimated tokens gets a 400 with --overflow-msg; /v1/messages/count_tokens gets the estimate. The estimate is
characters / 3.5: the fake has no tokenizer.

--script runs the interactive client on a pseudo-terminal (no -p): steps 'wait:S', 'type:TEXT', 'key:NAME', separated
by ';;'; the screen goes to <work>/screen.log with a time per chunk.

The raw trace, the request bodies and the screen log stay in the work directory: they hold local paths and the
session's ids. --scrub-out DIR writes DIR/<work's name>.json, the copy that can be committed (scrub_trace).
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
import pty
import re
import select
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import termios
import threading
import time
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
E2E = ROOT / "research/n5/results/claude_backend/e2e1"
MEASURED_CLIENT = "2.1.322"  # the client of the recorded traces: the fallback when `claude --version` gives no version
KEYS = {"enter": b"\r", "esc": b"\x1b", "ctrl-c": b"\x03", "down": b"\x1b[B", "tab": b"\t", "blur": b"\x1b[O",
        "focus": b"\x1b[I"}
SUMMARY_TEXT = ("<analysis>Reading data files.</analysis><summary>The user asked to read the data files one at a "
                "time; several were read. Continue with the next file.</summary>")
NOT_FOUND = {"type": "error", "error": {"type": "not_found_error", "message": "not found"}}
LAST_KEPT = 200  # characters of a request's last message in the scrubbed copy
# values that name a session, a prompt, a user or a machine, by their key (lower case) and by their shape
ID_KEYS = {"x-claude-code-session-id", "x-claude-code-prompt-id", "user_id", "userid", "session_id", "sessionid",
           "device_id", "deviceid", "machine_id", "machineid", "account_uuid", "organization_uuid"}
ID_SHAPE = re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
                      r"|\b[0-9a-fA-F]{32,}\b")
KEY_HEADERS = ("x-api-key", "authorization")
# an environment variable that holds a credential, in any case
KEY_NAME = re.compile(r"((^|_)(KEY|TOKEN)|SECRET|PASSWORD)$", re.IGNORECASE)
KEY_SHAPE = re.compile(r"sk-ant-[A-Za-z0-9_-]+|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}"
                       r"|Bearer\s+[A-Za-z0-9._~+/=-]+", re.IGNORECASE)


def harness() -> Any:
    """e2e1.py, loaded by path: it is not in a package."""
    spec = importlib.util.spec_from_file_location("e2e1", E2E / "e2e1.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["e2e1"] = mod
    spec.loader.exec_module(mod)
    return mod


def est_tokens(body: dict) -> int:
    """A stable estimate (characters / 3.5 of the JSON of system, tools and messages): the fake has no tokenizer."""
    n = sum(len(json.dumps(body.get(k, ""), ensure_ascii=False)) for k in ("system", "tools", "messages"))
    return int(n / 3.5)


def block_types(messages: list) -> dict[str, int]:
    """Content block types over the conversation; a block inside a tool_result counts as 'tool_result>type'."""
    seen: dict[str, int] = {}
    for m in messages:
        c = m.get("content")
        for b in c if isinstance(c, list) else []:
            t = str(b.get("type"))
            seen[t] = seen.get(t, 0) + 1
            for inner in b.get("content", []) if isinstance(b.get("content"), list) else []:
                t2 = f"{t}>{inner.get('type')}"
                seen[t2] = seen.get(t2, 0) + 1
    return seen


class Fake:
    """The scripted server on a free loopback port. a: the parsed options (turns, files, limit, overflow_msg,
    usage_scale, usage_out, first_byte_s, ping_s, text_only); out: where the request bodies go. records: one per
    request, in arrival order."""

    def __init__(self, a: argparse.Namespace, out: Path) -> None:
        self.a, self.out, self.n, self.lock = a, out, 0, threading.Lock()
        self.t0 = time.monotonic()
        self.records: list[dict] = []
        self.issued = 0
        fake = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                pass

            def do_GET(self) -> None:
                fake.record(self, None)
                self._json(404, NOT_FOUND)

            def do_POST(self) -> None:
                raw = self.rfile.read(int(self.headers.get("content-length", "0")))
                try:
                    body = json.loads(raw)
                except ValueError:
                    body = None
                if not isinstance(body, dict):
                    body = {"unparsed": len(raw)}
                rec = fake.record(self, body)
                path = self.path.split("?")[0]
                if path.endswith("/count_tokens"):
                    rec["answer"] = "count"
                    self._json(200, {"input_tokens": est_tokens(body)})
                elif path.endswith("/v1/messages"):
                    fake.answer(self, body, rec)
                else:
                    self._json(404, NOT_FOUND)

            def _json(self, status: int, obj: dict) -> None:
                data = json.dumps(obj).encode()
                self.send_response(status)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()

    def record(self, h: BaseHTTPRequestHandler, body: dict | None) -> dict:
        """The request's record (the credential headers masked); its body goes to body_NNN.json."""
        with self.lock:
            self.n += 1
            seq = self.n
        heads = {k.lower(): ("<key>" if k.lower() in KEY_HEADERS else v) for k, v in h.headers.items()}
        rec: dict[str, Any] = {"seq": seq, "t": round(time.monotonic() - self.t0, 2), "method": h.command,
                               "path": h.path, "headers": heads}
        if body is not None:
            (self.out / f"body_{seq:03d}.json").write_text(json.dumps(body, ensure_ascii=False))
            msgs = body.get("messages", []) if isinstance(body.get("messages"), list) else []
            tools = body.get("tools", []) if isinstance(body.get("tools"), list) else []
            sys_text = json.dumps(body.get("system", ""), ensure_ascii=False)
            last = json.dumps(msgs[-1].get("content") if msgs else "", ensure_ascii=False)
            rec.update({
                "model": body.get("model"), "keys": sorted(body), "max_tokens": body.get("max_tokens"),
                "stream": body.get("stream"), "thinking": body.get("thinking"), "temperature": body.get("temperature"),
                "top_k": body.get("top_k"), "tool_choice": body.get("tool_choice"),
                "context_management": body.get("context_management"), "output_config": body.get("output_config"),
                "system_sha": hashlib.sha256(sys_text.encode()).hexdigest()[:12], "system_chars": len(sys_text),
                "system_kind": type(body.get("system")).__name__,
                "tools": [t.get("name") for t in tools],
                "tool_keys": sorted({k for t in tools for k in t}),
                "tools_chars": len(json.dumps(tools)),
                "n_messages": len(msgs), "roles": "".join(str(m.get("role", "?"))[0] for m in msgs)[-60:],
                "blocks": block_types(msgs), "est_tokens": est_tokens(body),
                "first_sha": hashlib.sha256(json.dumps(msgs[:1], ensure_ascii=False).encode()).hexdigest()[:12],
                "last": last[:300], "last_all": last[-6000:],
            })
        with self.lock:
            self.records.append(rec)
        return rec

    def answer(self, h: Any, body: dict, rec: dict) -> None:
        """The scripted answer to a /v1/messages request, streamed or not as the request asks."""
        a = self.a
        est = rec["est_tokens"]
        if a.limit and est > a.limit:
            msg = a.overflow_msg.replace("{n}", str(est)).replace("{m}", str(a.limit))
            rec["answer"] = f"400 {msg}"
            h._json(400, {"type": "error", "error": {"type": "invalid_request_error", "message": msg}})
            return
        # the main loop's requests carry the tools and an output cap; anything else gets the text
        agent = "Read" in rec["tools"] and body.get("max_tokens", 0) and not a.text_only
        if "<summary> block" in rec["last_all"]:  # the client's compaction instruction
            block = {"type": "text", "text": SUMMARY_TEXT}
            stop = "end_turn"
            rec["answer"] = "SUMMARY"
        elif agent and self.issued < a.turns:
            name = a.files[self.issued % len(a.files)]
            self.issued += 1
            if a.bash:  # the Bash tool instead of Read, with this command each turn
                block = {"type": "tool_use", "id": f"toolu_{rec['seq']:04d}", "name": "Bash",
                         "input": {"command": a.bash, "description": "trace"}}
                rec["answer"] = "tool Bash"
            else:
                block = {"type": "tool_use", "id": f"toolu_{rec['seq']:04d}", "name": "Read",
                         "input": {"file_path": name}}
                rec["answer"] = f"tool Read {Path(name).name}"
            stop = "tool_use"
        else:
            block = {"type": "text", "text": "Done."}
            stop = "end_turn"
            rec["answer"] = "text"
        usage_in = int(est * a.usage_scale)
        rec["usage_in"] = usage_in
        mid = f"msg_{rec['seq']:04d}"
        if not body.get("stream"):
            h._json(200, {"id": mid, "type": "message", "role": "assistant", "model": body.get("model"),
                          "content": [block], "stop_reason": stop, "stop_sequence": None,
                          "usage": {"input_tokens": usage_in, "output_tokens": a.usage_out}})
            return
        h.send_response(200)
        h.send_header("content-type", "text/event-stream")
        h.send_header("cache-control", "no-cache")
        h.send_header("connection", "close")
        h.end_headers()

        def ev(name: str, obj: dict) -> None:
            h.wfile.write(f"event: {name}\ndata: {json.dumps(obj)}\n\n".encode())
            h.wfile.flush()

        try:
            if a.first_byte_s and agent:  # a silent start, with pings every ping_s when asked
                t_end = time.monotonic() + a.first_byte_s
                while time.monotonic() < t_end:
                    time.sleep(min(a.ping_s or 5.0, max(0.0, t_end - time.monotonic())))
                    if a.ping_s:
                        ev("ping", {"type": "ping"})
            ev("message_start", {"type": "message_start", "message": {
                "id": mid, "type": "message", "role": "assistant", "model": body.get("model"), "content": [],
                "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": usage_in, "output_tokens": 1}}})
            if block["type"] == "text":
                ev("content_block_start", {"type": "content_block_start", "index": 0,
                                           "content_block": {"type": "text", "text": ""}})
                ev("content_block_delta", {"type": "content_block_delta", "index": 0,
                                           "delta": {"type": "text_delta", "text": block["text"]}})
            else:
                ev("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {
                    "type": "tool_use", "id": block["id"], "name": block["name"], "input": {}}})
                ev("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {
                    "type": "input_json_delta", "partial_json": json.dumps(block["input"])}})
            ev("content_block_stop", {"type": "content_block_stop", "index": 0})
            ev("message_delta", {"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None},
                                 "usage": {"output_tokens": a.usage_out}})
            ev("message_stop", {"type": "message_stop"})
            rec["sent_s"] = round(time.monotonic() - self.t0, 2)
        except OSError as x:
            rec["client_gone"] = f"{type(x).__name__} at {round(time.monotonic() - self.t0, 2)}"


def stop_group(p: subprocess.Popen) -> None:
    """SIGTERM to the client's process group, SIGKILL after 20 s."""
    os.killpg(p.pid, signal.SIGTERM)
    try:
        p.wait(timeout=20)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        p.wait()


def run_piped(cmd: list[str], cwd: Path, env: dict[str, str], timeout: float) -> tuple[str, str, int, bool]:
    """The -p client: (stdout, stderr, return code, timed out)."""
    p = subprocess.Popen(cmd, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        out, err = p.communicate(timeout=timeout)
        return out, err, p.returncode, False
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGTERM)
        try:
            out, err = p.communicate(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            out, err = p.communicate()
        return out, err, p.returncode, True


def run_pty(cmd: list[str], cwd: Path, env: dict[str, str], script: str, timeout: float,
            screen_log: Path) -> tuple[str, str, int, bool]:
    """An interactive client on a 40 x 140 pseudo-terminal, driven by a fixed script ('wait:S', 'type:TEXT',
    'key:NAME' of KEYS, separated by ';;'). The screen is logged with a time per chunk ('@@seconds@@'). A client
    still running at the script's end, or at the timeout, is stopped and counts as timed out."""
    steps = [step.partition(":")[::2] for step in script.split(";;")]
    bad = [f"{kind}:{val}" for kind, val in steps
           if kind not in ("wait", "type") and (kind, val in KEYS) != ("key", True)]
    if bad:
        raise SystemExit(f"cc_trace: unknown script steps {bad}")
    master, slave = pty.openpty()
    fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 40, 140, 0, 0))
    p = subprocess.Popen(cmd, cwd=cwd, env={**env, "TERM": "xterm-256color"}, stdin=slave, stdout=slave, stderr=slave,
                         start_new_session=True)
    os.close(slave)
    t0 = time.monotonic()
    with open(screen_log, "wb") as log:
        def pump(until: float) -> None:
            """Log what the client prints until the time is up, or it has exited and nothing is left to read."""
            while time.monotonic() < until:
                ready, _, _ = select.select([master], [], [], 0.2)
                if not ready:
                    if p.poll() is not None:
                        return
                    continue
                try:
                    data = os.read(master, 65536)
                except OSError:  # EIO: the client closed its terminal
                    data = b""
                if not data:
                    try:  # it is exiting: its status is a moment behind its terminal
                        p.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        pass
                    return
                log.write(f"\n@@{time.monotonic() - t0:.2f}@@\n".encode() + data)
                if b"\x1b[6n" in data:  # the cursor-position query a terminal must answer
                    os.write(master, b"\x1b[1;1R")

        for kind, val in steps:
            if time.monotonic() - t0 > timeout or p.poll() is not None:
                break
            if kind == "wait":
                pump(min(t0 + timeout, time.monotonic() + float(val)))
            elif kind == "type":
                os.write(master, val.encode())
            else:
                os.write(master, KEYS[val])
        timed_out = p.poll() is None
        if timed_out:
            stop_group(p)
        pump(time.monotonic() + 1.0)  # what it printed last
    os.close(master)
    return "", "", p.returncode, timed_out


def noise_png(side: int) -> bytes:
    """A side x side RGB PNG of random bytes: it does not compress, so its size is about 3 * side * side."""
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    raw = b"".join(bytes(1) + os.urandom(side * 3) for _ in range(side))
    return (bytes([0x89]) + b"PNG" + bytes([13, 10, 26, 10])
            + chunk(b"IHDR", struct.pack(">IIBBBBB", side, side, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 1)) + chunk(b"IEND", b""))


def client_version(claude: str, env: dict[str, str]) -> str:
    """The installed client's version (`claude --version` prints 'X.Y.Z (Claude Code)'), else '' (unknown)."""
    try:
        out = subprocess.run([claude, "--version"], capture_output=True, text=True, env=env, timeout=60).stdout
    except (OSError, subprocess.TimeoutExpired):
        out = ""
    m = re.match(r"\s*(\d+\.\d+\.\d+)", out)
    return m[1] if m else ""


def seed_home(home: Path, repo: Path, key: str, version: str, seed_key: bool) -> None:
    """A first interactive run asks for a theme, the security notes, the custom API key and the folder's trust:
    answered here, in the throwaway home. Without seed_key the key question is left to the session."""
    approved = {"customApiKeyResponses": {"approved": [key[-20:]], "rejected": []}} if seed_key else {}
    (home / ".claude" / ".claude.json").write_text(json.dumps({
        "hasCompletedOnboarding": True, "lastOnboardingVersion": version, **approved,
        "projects": {str(repo): {"hasTrustDialogAccepted": True, "hasCompletedProjectOnboarding": True}}}))
    (home / ".claude" / "settings.json").write_text(json.dumps({"theme": "dark"}))


def interactive(cmd: list[str]) -> list[str]:
    """The -p command without what only -p takes: the prompt, the JSON output, --no-session-persistence."""
    cmd = list(cmd)
    for flag, n in (("-p", 2), ("--output-format", 2), ("--no-session-persistence", 1)):
        i = cmd.index(flag)
        del cmd[i:i + n]
    return cmd


def redact(obj: Any, allowed_key: str, name: str = "") -> Any:
    """Ids and credentials in a JSON value: a value under an ID_KEYS name, a UUID or a run of 32 or more hex digits
    becomes '<id>'; a credential header, a credential variable (a dict entry or a 'K=V' string) and a key-shaped
    string become '<key>'. allowed_key (the harness's dummy key) stays."""
    if isinstance(obj, dict):
        return {k: redact(v, allowed_key, str(k)) for k, v in obj.items()}
    if isinstance(obj, list):
        return [redact(x, allowed_key, name) for x in obj]
    if not isinstance(obj, str):
        return obj
    if name.lower() in ID_KEYS:
        return "<id>"
    if (name.lower() in KEY_HEADERS or KEY_NAME.search(name)) and obj != allowed_key:
        return "<key>"
    var, eq, val = obj.partition("=")
    if eq and KEY_NAME.search(var) and val != allowed_key:
        return f"{var}=<key>"
    return ID_SHAPE.sub("<id>", KEY_SHAPE.sub("<key>", obj))


# the start of a credential cut by a record's end: too short for KEY_SHAPE, still a part of the secret (Codex r5)
KEY_TAIL = re.compile(r"(sk-ant-|gh[pousr]_|github_pat_|bearer\s+)[A-Za-z0-9._~+/=-]*$", re.IGNORECASE)


def cut_keys(text: str) -> str:
    return KEY_TAIL.sub("<key>", KEY_SHAPE.sub("<key>", text))


def scrub_cut(e: Any, text: str, subs: list[tuple[str, str]], n: int) -> str:
    """text scrubbed of the local paths, then cut to n characters. The record keeps 300 characters of a message, so
    text can end inside a path: an end that is the start of a replaced path gets that path's placeholder."""
    for path, placeholder in subs:
        k = next((k for k in range(len(path) - 1, 3, -1) if text.endswith(path[:k])), 0)
        if k:
            text = text[:-k] + placeholder
            break
    return cut_keys(e.scrub(cut_keys(text), subs)[:n])


def scrub_trace(e: Any, trace: dict, work: Path) -> dict:
    """The trace as it can be committed: the work directory, the repo root, the home directory and the user's name
    replaced (e2e1.scrub, as the E2E records), ids and credentials replaced (redact), each request without last_all
    and with LAST_KEPT characters of last. Refuses when a local name is still there."""
    home = Path.home()
    paths = [(str(work / "home"), "<work-home>"), (str(work), "<work>"), (str(ROOT), "<repo-root>"), (str(home), "<home>")]
    # Claude Code names a session's project directory after its path with '/' as '-' (persisted outputs cite it)
    dashed = [(p.replace("/", "-"), f"<{n.strip('<>')}-dashed>") for p, n in paths]
    subs = sorted([*paths, *dashed, (home.name, "<user>")], key=lambda x: -len(x[0]))
    requests = []
    for r in trace.get("requests", []):
        r = {k: v for k, v in r.items() if k != "last_all"}
        if "last" in r:
            r["last"] = scrub_cut(e, r["last"], subs, LAST_KEPT)
        requests.append(r)
    out = redact(e.scrub({**trace, "requests": requests}, subs), e.KEY)
    if "work" in out.get("args", {}):
        out["args"]["work"] = "<work>"  # also when it was given as a relative path
    found = e.leaks(json.dumps(out), [str(home), home.name, os.environ.get("USER", ""), str(work.parent),
                                      str(work.parent).replace("/", "-")])
    if found:
        raise SystemExit(f"cc_trace: the scrubbed trace still contains {found}")
    return out


def write_scrubbed(e: Any, trace: dict, work: Path, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{work.name}.json"
    path.write_text(json.dumps(scrub_trace(e, trace, work), indent=1) + "\n")
    return path


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("name")
    ap.add_argument("--work", type=Path, required=True, help="a fresh throwaway directory (HOME, repo, raw trace)")
    ap.add_argument("--env", action="append", default=[], help="K=V added to the client's environment")
    ap.add_argument("--unset", action="append", default=[], help="a variable removed from the client's environment")
    ap.add_argument("--turns", type=int, default=3, help="Read calls the fake asks for before 'Done.'")
    ap.add_argument("--file-kb", type=int, default=8, help="size of each of the 40 data files")
    ap.add_argument("--limit", type=int, default=0, help="estimated tokens above which a request gets a 400")
    ap.add_argument("--overflow-msg", default="prompt is too long: {n} tokens > {m} maximum",
                    help="the 400's message; {n} is the request's estimate, {m} the limit")
    ap.add_argument("--usage-scale", type=float, default=1.0, help="reported input tokens = estimate x this")
    ap.add_argument("--usage-out", type=int, default=8, help="reported output tokens of every answer")
    ap.add_argument("--first-byte-s", type=float, default=0.0, help="silence before a main answer's first event")
    ap.add_argument("--ping-s", type=float, default=0.0, help="a ping event every S seconds of that silence")
    ap.add_argument("--timeout", type=float, default=240.0)
    ap.add_argument("--window", type=int, default=24576, help="the window client_env derives CLAUDE_CODE_MAX_CONTEXT_TOKENS from (N5 G408)")
    ap.add_argument("--prompt", default="Read the data files one at a time and then say Done.")
    ap.add_argument("--text-only", action="store_true", help="the fake never asks for a tool")
    ap.add_argument("--bash", default="", help="the fake calls Bash with this command instead of Read")
    ap.add_argument("--flags", default="", help="extra client flags, space separated")
    ap.add_argument("--png-kb", type=int, default=0, help="the first file is a noise PNG of about this size")
    ap.add_argument("--no-bare", action="store_true", help="the client without --bare")
    ap.add_argument("--unseed-key", action="store_true", help="--script: leave the custom API key question unanswered")
    ap.add_argument("--stale-login", action="store_true",
                    help="put an expired subscription login (dummy tokens) in the throwaway home, as after a "
                         "subscription ends")
    ap.add_argument("--script", default="", help="interactive session on a pseudo-terminal: steps 'wait:S', "
                    f"'type:TEXT', 'key:{'|'.join(KEYS)}', separated by ';;' (no -p)")
    ap.add_argument("--scrub-out", type=Path, help="also write the scrubbed trace to DIR/<work's name>.json")
    ap.add_argument("--scrub-only", action="store_true", help="scrub the existing <work>/trace.json, start nothing")
    return ap


def main() -> None:
    ap = parser()
    a = ap.parse_args()
    e = harness()
    if a.scrub_only:
        if not a.scrub_out:
            ap.error("--scrub-only needs --scrub-out")
        work = a.work.resolve()
        print(f"cc_trace: wrote {write_scrubbed(e, json.loads((work / 'trace.json').read_text()), work, a.scrub_out)}")
        return
    claude = shutil.which("claude")
    if not claude or not shutil.which("strace") or not shutil.which("bwrap"):
        raise SystemExit("cc_trace: needs claude, strace and bwrap on PATH")
    claude = os.path.realpath(claude)
    if a.work.exists():
        raise SystemExit(f"{a.work} exists: give a fresh throwaway directory")
    a.work.mkdir(parents=True, mode=0o700)  # the raw trace holds the run's key
    a.work.chmod(0o700)
    work = a.work.resolve()
    repo, home = work / "repo", work / "home"
    files = {f"data{i:02d}.txt": "".join(f"line {i} {j} the quick brown fox jumps over the lazy dog\n"
                                         for j in range(a.file_kb * 1024 // 52)) for i in range(40)}
    e.make_repo(repo, files)
    a.files = [str(repo / n) for n in sorted(files)]
    if a.png_kb:
        (repo / "img.png").write_bytes(noise_png(int((a.png_kb * 1024 / 3) ** 0.5)))
        a.files.insert(0, str(repo / "img.png"))
    fake = Fake(a, work)
    shutil.copy(E2E / "net_relay.py", work / "net_relay.py")  # the repo is under /home: hidden in the sandbox
    sock = Path(tempfile.mkdtemp(prefix="cct-"))
    unix = e.beside("net_relay").serve_unix(str(sock / "proxy.sock"), fake.port)
    env = e.claude_env(home, fake.port, a.window)
    for k in a.unset:
        env.pop(k, None)
    for kv in a.env:
        k, _, v = kv.partition("=")
        env[k] = v
    strace_log = work / "strace.log"
    cmd = e.sandbox_cmd(repo, home, strace_log, claude, fake.port, sock) + e.claude_cmd(claude, a.prompt, strace_log)
    cmd += a.flags.split()
    if a.no_bare:
        cmd.remove("--bare")
    if a.stale_login:
        (home / ".claude").mkdir(parents=True, exist_ok=True)
        (home / ".claude" / ".credentials.json").write_text(json.dumps({"claudeAiOauth": {
            "accessToken": "sk-ant-oat01-expired-dummy", "refreshToken": "sk-ant-ort01-expired-dummy", "expiresAt": 1,
            "scopes": ["user:inference", "user:profile"], "subscriptionType": "max"}}))
    t0 = time.monotonic()
    if a.script:
        seed_home(home, repo, env.get("ANTHROPIC_API_KEY") or env.get("ANTHROPIC_AUTH_TOKEN", ""), client_version(claude, env) or MEASURED_CLIENT, not a.unseed_key)
        out, err, rc, timed_out = run_pty(interactive(cmd), repo, env, a.script, a.timeout, work / "screen.log")
    else:
        out, err, rc, timed_out = run_piped(cmd, repo, env, a.timeout)
    unix.close()
    fake.close()
    shutil.rmtree(sock, ignore_errors=True)
    try:
        res = json.loads(out) if out.strip() else {}
    except ValueError:
        res = {"unparsed": out[:400]}
    keep = ("result", "num_turns", "is_error", "subtype", "stop_reason", "usage", "modelUsage")
    trace = {"name": a.name,
             "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items() if k != "files"},
             "env": {k: v for k, v in env.items() if k not in ("HOME", "CLAUDE_CONFIG_DIR", "TMPDIR")},
             "wall_s": round(time.monotonic() - t0, 1), "rc": rc, "timeout": timed_out,
             "claude": {k: res[k] for k in keep if k in res} if isinstance(res, dict) else {},
             "stderr": (err or "")[-600:],
             "outside_connects": e.connects_outside_loopback(strace_log.read_text() if strace_log.exists() else ""),
             "requests": fake.records}
    (work / "trace.json").write_text(json.dumps(trace, indent=1))
    print(f"{a.name}: rc {rc} timeout {timed_out} wall {trace['wall_s']} s, {len(fake.records)} requests, "
          f"outside {trace['outside_connects']}")
    for r in fake.records:
        print(f"  {r['seq']:3d} t={r['t']:7.2f} {r['method']} {r['path'][:40]:40s} model={r.get('model')} "
              f"est={r.get('est_tokens')} msgs={r.get('n_messages')} max={r.get('max_tokens')} "
              f"sys={r.get('system_sha')} tools={len(r.get('tools', []))} -> {r.get('answer')}")
    print("  result:", json.dumps(trace["claude"])[:500])
    if err:
        print("  stderr:", err[-300:].replace("\n", " | "))
    if a.scrub_out:
        print(f"  scrubbed: {write_scrubbed(e, trace, work, a.scrub_out)}")


if __name__ == "__main__":
    main()

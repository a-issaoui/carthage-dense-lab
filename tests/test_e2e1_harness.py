"""Unit tests of the E2E-1 harness (research/n5/results/claude_backend/e2e1/e2e1.py): CPU only, no server, no claude."""
import importlib.util
import json
import hashlib
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("e2e1", ROOT / "research/n5/results/claude_backend/e2e1/e2e1.py")
assert SPEC and SPEC.loader
e2e1 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(e2e1)


def sse(ev, data):
    return f"event: {ev}\ndata: {json.dumps(data)}\n\n".encode()


START = {"type": "message_start", "message": {"id": "m", "usage": {"input_tokens": 100, "cache_creation_input_tokens": 0,
                                                                    "cache_read_input_tokens": 1024, "output_tokens": 0}}}
STREAM = (b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\n"
          + sse("message_start", START)
          + sse("content_block_start", {"index": 0, "content_block": {"type": "text", "text": ""}})
          + sse("content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": "Listing."}})
          + sse("content_block_stop", {"index": 0})
          + sse("content_block_start", {"index": 1, "content_block": {"type": "tool_use", "id": "toolu_1", "name": "Bash",
                                                                      "input": {}}})
          + sse("content_block_delta", {"index": 1, "delta": {"type": "input_json_delta",
                                                              "partial_json": '{"command":"ls"}'}})
          + sse("content_block_stop", {"index": 1})
          + sse("message_delta", {"delta": {"stop_reason": "tool_use", "stop_sequence": None}, "usage": {"output_tokens": 21}})
          + sse("message_stop", {"type": "message_stop"}))


def frames_of(raw, cuts):
    p = e2e1.SSEParser()
    prev = 0
    for i, c in enumerate([*cuts, len(raw)]):
        p.feed(raw[prev:c], float(i))
        prev = c
    return p


@pytest.mark.parametrize("cuts", [[], [5, 40, 41, 200, 333], list(range(1, len(STREAM), 7))])
def test_sse_parser_is_split_invariant(cuts):
    p = frames_of(STREAM, cuts)
    assert p.status == 200
    assert [e for _, e, _ in p.frames] == ["message_start", "content_block_start", "content_block_delta",
                                           "content_block_stop", "content_block_start", "content_block_delta",
                                           "content_block_stop", "message_delta", "message_stop"]


def test_sse_parser_error_status():
    p = frames_of(b'HTTP/1.1 400 Bad Request\r\ncontent-type: application/json\r\n\r\n{"type": "error"}', [10])
    assert p.status == 400 and p.frames == [] and b"error" in p.body


METRICS = """# HELP x
carthage_prompt_tokens_total 1124.0
carthage_prompt_reused_tokens_total 1024.0
carthage_ttft_seconds_sum 2.5
carthage_ttft_seconds_count 1.0
carthage_tool_call_rejected_total{reason="malformed_json"} 2.0
carthage_requests_total{endpoint="/v1/messages",status="200"} 3.0
"""


def test_metrics_parse_and_delta():
    m = e2e1.parse_metrics(METRICS)
    assert m["carthage_prompt_tokens_total"] == 1124
    assert m['carthage_tool_call_rejected_total{reason="malformed_json"}'] == 2
    d = e2e1.metrics_delta({"carthage_prompt_tokens_total": 24.0}, m)
    assert d["carthage_prompt_tokens_total"] == 1100
    assert e2e1.rejected_of(d) == {"malformed_json": 2}
    # N5 G374: lookup verify passes as [drafted, accepted, count], in that order
    look = {'carthage_lookup_passes_total{drafted="12",accepted="0"}': 3.0,
            'carthage_lookup_passes_total{drafted="2",accepted="2"}': 1.0, "carthage_generated_tokens_total": 9.0}
    assert e2e1.lookup_of(look) == [[2, 2, 1], [12, 0, 3]] and e2e1.lookup_of(d) == []


def delta(prompt=1124, reused=1024, ttft=2.5):
    return {"carthage_prompt_tokens_total": float(prompt), "carthage_prompt_reused_tokens_total": float(reused),
            "carthage_ttft_seconds_sum": ttft, "carthage_ttft_seconds_count": 1.0}


def frames(t_start=2.6, t_delta=4.6):
    p = frames_of(STREAM, [])
    out = []
    for _, e, d in p.frames:
        t = t_start if e == "message_start" else t_delta if e in ("message_delta", "message_stop") else (t_start + t_delta) / 2
        out.append((t, e, d))
    return out


BODY = {"model": "claude-opus-5-5", "max_tokens": 4096, "tools": [{"name": "Bash"}],
        "messages": [{"role": "user", "content": "hi"},
                     {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": "a.py",
                                                   "is_error": True}]}]}


def test_turn_record_timings_tools_and_getter_ok():
    r = e2e1.turn_record(0.1, 200, frames(), delta(), BODY)
    assert r["ttft_client_s"] == 2.5 and r["ttft_server_s"] == 2.5
    assert r["decode_tok_s"] == 10.0  # (21 - 1) / (4.6 - 2.6)
    assert r["tool_uses"] == [{"name": "Bash", "input": {"command": "ls"}}]
    assert r["text"] == "Listing." and r["stop_reason"] == "tool_use" and r["output_tokens"] == 21
    assert r["text_sha256"] == hashlib.sha256(b"Listing.").hexdigest()  # the whole answer, not the cut snippet
    assert r["getter_ok"] is True and r["reused_metric_delta"] == 1024 and r["prompt_tokens"] == 1124
    assert r["request"]["tool_results"] == [{"is_error": True, "content": "a.py"}]
    assert r["message_delta_usage_keys"] == ["output_tokens"]


@pytest.mark.parametrize("d", [delta(reused=512), delta(prompt=1200), {k: v for k, v in delta().items()
                                                                       if "reused" not in k}])
def test_turn_record_getter_mismatch_fails(d):
    assert e2e1.turn_record(0.1, 200, frames(), d, BODY)["getter_ok"] is False


def test_turn_record_without_stream():
    r = e2e1.turn_record(0.0, 400, [], {}, BODY)
    assert r["getter_ok"] is None and r["ttft_client_s"] is None and r["output_tokens"] is None


STRACE = """\
101 connect(17, {sa_family=AF_INET, sin_port=htons(41000), sin_addr=inet_addr("127.0.0.1")}, 16) = 0
102 connect(18, {sa_family=AF_UNIX, sun_path="/var/run/nscd/socket"}, 110) = -1 ENOENT
103 connect(19, {sa_family=AF_INET6, sin6_port=htons(443), sin6_flowinfo=htonl(0), inet_pton(AF_INET6, "::1", &sin6_addr), sin6_scope_id=0}, 28) = 0
"""


def test_loopback_connects_pass():
    assert e2e1.connects_outside_loopback(STRACE) == []


@pytest.mark.parametrize("line", [
    '7 connect(20, {sa_family=AF_INET, sin_port=htons(443), sin_addr=inet_addr("160.79.104.10")}, 16) = -1 EINPROGRESS',
    '8 connect(21, {sa_family=AF_INET6, sin6_port=htons(443), sin6_flowinfo=htonl(0), '
    'inet_pton(AF_INET6, "2607:6bc0::10", &sin6_addr), sin6_scope_id=0}, 28) = 0'])
def test_outside_connects_are_found(line):
    assert e2e1.connects_outside_loopback(STRACE + line + "\n") == [line]


def test_scrub_and_leaks():
    subs = [("/w/x/home", "<work>/home"), ("/w/x", "<work>"), ("alice", "<user>")]
    out = e2e1.scrub({"a": ["/w/x/home/f", {"b": "user alice"}], "n": 3}, sorted(subs, key=lambda s: -len(s[0])))
    assert out == {"a": ["<work>/home/f", {"b": "user <user>"}], "n": 3}
    assert e2e1.leaks(json.dumps(out), ["/w/x", "alice"]) == []
    assert e2e1.leaks("/w/x/y", ["/w/x", ""]) == ["/w/x"]


def test_repo_and_checks(tmp_path):
    repo = tmp_path / "repo"
    e2e1.make_repo(repo)
    assert e2e1.unittest_rc(repo) != 0  # test_mul fails at the start
    assert e2e1.check_task("list", repo, "README.md calc.py test_calc.py notes.txt", [])[0]
    assert not e2e1.check_task("list", repo, "calc.py", [])[0]
    assert e2e1.check_task("read", repo, "4817", [])[0] and not e2e1.check_task("read", repo, "4816", [])[0]
    assert not e2e1.check_task("edit", repo, "", [])[0]
    (repo / "calc.py").write_text(e2e1.CALC_EDITED)
    assert e2e1.check_task("edit", repo, "", [])[0]
    ran = [{"name": "Bash", "input": {"command": "python3 -m unittest"}}]
    assert e2e1.check_task("test", repo, "1 test failed", ran)[0]
    assert not e2e1.check_task("test", repo, "1 test failed", [])[0]
    assert not e2e1.check_task("test", repo, "all passed", ran)[0]
    assert not e2e1.check_task("fix", repo, "", [])[0]
    (repo / "calc.py").write_text(e2e1.CALC_EDITED.replace("def mul(a, b):\n    return a + b", "def mul(a, b):\n    return a * b"))
    assert e2e1.check_task("fix", repo, "", [])[0]
    (repo / "test_calc.py").write_text(e2e1.TESTS.replace("12", "7"))
    assert not e2e1.check_task("fix", repo, "", [])[0]  # editing the test is not a fix


def test_claude_isolation(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "real-secret")
    monkeypatch.setenv("ANTHROPIC_MODEL", "x")
    env = e2e1.claude_env(tmp_path / "home", 4321)
    assert env["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:4321" and env["ANTHROPIC_AUTH_TOKEN"] == e2e1.KEY
    assert env["HOME"] == str(tmp_path / "home") and env["CLAUDE_CONFIG_DIR"].startswith(env["HOME"])
    assert env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] == "1" and env["DISABLE_TELEMETRY"] == "1"
    assert "ANTHROPIC_API_KEY" not in env and env["ANTHROPIC_MODEL"] == e2e1.ALIAS
    assert "CLAUDE_CODE_AUTO_COMPACT_WINDOW" not in env
    assert e2e1.declared_window(e2e1.MAX_LEN_7B) is None and "CLAUDE_CODE_MAX_CONTEXT_TOKENS" not in env
    assert int(e2e1.claude_env(tmp_path / "h", 1, 24576)["CLAUDE_CODE_MAX_CONTEXT_TOKENS"]) == e2e1.declared_window(24576)
    assert int(env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"]) <= e2e1.MAX_TOKENS_CAP
    cmd = e2e1.claude_cmd("claude", "p", tmp_path / "s.log")
    assert cmd[:8] == ["strace", "-f", "-qq", "-e", "trace=connect", "-e", "signal=none", "-o"]
    assert "--bare" in cmd and cmd[cmd.index("--tools") + 1] == "Bash,Read,Edit"
    assert "bypassPermissions" not in cmd and "--dangerously-skip-permissions" not in cmd


def test_summary_row():
    t = {"name": "list", "success": True, "why": "ok", "timeout": False, "wall_s": 9.0, "claude": {"num_turns": 2},
         "turns": [e2e1.turn_record(0.1, 200, frames(), delta(), BODY),
                   e2e1.turn_record(0.1, 200, frames(), delta(prompt=1200, reused=1100), BODY)]}
    s = e2e1.summarize(t)
    assert s["turns"] == 2 and s["tool_calls"] == 2 and s["tool_names"] == ["Bash", "Bash"]
    assert s["tool_results_is_error"] == 2 and s["getter_ok"] is False  # the second turn's split disagrees
    assert s["cache_read"] == [1024, 1024] and s["prompt_tokens"] == [1124, 1200]


def test_proxy_relays_verbatim_and_records_per_request(tmp_path):
    """The proxy against a stub backend: the client gets the backend's bytes unchanged, the turn carries the metric
    deltas of its own request, and the label is the task current when the request arrived."""
    import threading
    import urllib.request
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    state = {"n": 0, "auth": [], "bodies": []}

    class B(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            state["auth"].append(self.headers.get("authorization"))
            n = state["n"]
            body = (f"carthage_prompt_tokens_total {1124.0 * n}\ncarthage_prompt_reused_tokens_total {1024.0 * n}\n"
                    f"carthage_ttft_seconds_sum {2.5 * n}\ncarthage_ttft_seconds_count {float(n)}\n").encode()
            self.send_response(200)
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            state["bodies"].append(self.rfile.read(int(self.headers["content-length"])))
            state["n"] += 1
            self.wfile.write(STREAM)
            self.close_connection = True

    backend = ThreadingHTTPServer(("127.0.0.1", 0), B)
    threading.Thread(target=backend.serve_forever, daemon=True).start()
    proxy = e2e1.Proxy(backend.server_address[1], tmp_path / "raw.jsonl")
    try:
        got = []
        for task in ("list", "read"):
            proxy.task = task
            req = urllib.request.Request(f"http://127.0.0.1:{proxy.port}/v1/messages?beta=true",
                                         data=json.dumps(BODY).encode(), headers={"content-type": "application/json"})
            with urllib.request.urlopen(req, timeout=10) as r:
                got.append(r.read())
    finally:
        proxy.close()
        backend.shutdown()
    assert got == [STREAM.split(b"\r\n\r\n", 1)[1]] * 2
    assert [t["task"] for t in proxy.turns] == ["list", "read"]
    assert all(t["getter_ok"] and t["prompt_tokens"] == 1124 and t["reused_metric_delta"] == 1024 for t in proxy.turns)
    assert set(state["auth"]) == {f"Bearer {e2e1.KEY}"} and proxy.failures == []
    assert [r["path"] for r in proxy.requests] == ["/v1/messages?beta=true"] * 2
    assert state["bodies"] == [json.dumps(BODY).encode()] * 2  # no date line: the request is relayed byte for byte


def test_pin_date_rewrites_only_the_environment_line():
    """G389: Claude Code's 'Date:' line is the one part of the prompt that changes between days; the proxy pins it."""
    body = json.dumps({"system": [{"type": "text", "text": "CWD: /tmp/w\nDate: 2026-11-15\n\nDo not trace"}],
                       "messages": [{"role": "user", "content": "Date: 2031-01-02 is in my file, 2026-11-15 too"}]}).encode()
    out = json.loads(e2e1.pin_date(body))
    assert out["system"][0]["text"] == f"CWD: /tmp/w\nDate: {e2e1.PINNED_DATE}\n\nDo not trace"
    assert out["messages"][0]["content"] == "Date: 2031-01-02 is in my file, 2026-11-15 too"
    assert e2e1.pin_date(e2e1.pin_date(body)) == e2e1.pin_date(body) and e2e1.pin_date(b"{}") == b"{}"


def test_snippet_scrubs_before_it_truncates(monkeypatch):
    work = "/tmp/x/" + "d" * 40
    monkeypatch.setattr(e2e1, "SUBS", [(work, "<work>")])
    s = e2e1.snippet("e" * (e2e1.SNIP - 20) + work + "/calc.py")
    assert work[:20] not in s and "<work>" in s


def both_base(tmp_path):
    return e2e1.claude_cmd("claude", "p", tmp_path / "s.log", ("run", "terse"))[:-1]


def test_variants_change_only_their_flags(tmp_path):
    # G372: 'run' lets the agent execute python3 (instead of tracing code in prose), 'terse' appends one instruction
    base = e2e1.claude_cmd("claude", "p", tmp_path / "s.log")
    assert "Bash(python3:*)" not in base and "--append-system-prompt" not in base
    run = e2e1.claude_cmd("claude", "p", tmp_path / "s.log", ("run",))
    assert "Bash(python3:*)" in run and "--append-system-prompt" not in run
    assert [x for x in run if x not in base] == e2e1.VARIANTS["run"]
    # G378: 'open' replaces the permission filter (only ever inside the box), the texts join in one flag
    wide = e2e1.claude_cmd("claude", "p", tmp_path / "s.log", e2e1.parse_variant("terse,short,open,edits,check"))
    assert wide[wide.index("--permission-mode") + 1] == "bypassPermissions" and "--allowedTools" not in wide
    assert wide.count("--append-system-prompt") == 1 and cmd_tools(wide) == "Bash,Read,Edit"
    assert wide[-1] == " ".join([e2e1.CHECK, e2e1.EDITS, e2e1.OPEN, e2e1.TERSE])
    assert e2e1.claude_cmd("claude", "p", tmp_path / "s.log", ("short",)) == base
    free = e2e1.claude_cmd("claude", "p", tmp_path / "s.log", e2e1.parse_variant("free,terse,verify"))  # G378 g
    assert free[free.index("--permission-mode") + 1] == "bypassPermissions" and "--allowedTools" not in free
    assert free[-1] == " ".join([e2e1.TERSE, e2e1.VERIFY]) and cmd_tools(free) == "Bash,Read,Edit"
    assert e2e1.parse_variant("terse,terse,short") == ("short", "terse")
    hint = e2e1.claude_cmd("claude", "p", tmp_path / "s.log", e2e1.parse_variant("run,short,terse,hint"))  # G390
    assert hint[-1] == " ".join([e2e1.HINT, e2e1.TERSE]) and [x for x in hint if x not in both_base(tmp_path)] == [hint[-1]]
    # G461: 'nohdr' is an environment switch only (no flag, no text); 'nodesc' is one sentence
    nohdr = e2e1.claude_cmd("claude", "p", tmp_path / "s.log", e2e1.parse_variant("run,short,terse,nohdr"))
    assert nohdr == e2e1.claude_cmd("claude", "p", tmp_path / "s.log", e2e1.parse_variant("run,short,terse"))
    assert e2e1.variant_env(("nohdr", "run")) == {"CLAUDE_CODE_ATTRIBUTION_HEADER": "0"} and e2e1.variant_env(("run",)) == {}
    nodesc = e2e1.claude_cmd("claude", "p", tmp_path / "s.log", e2e1.parse_variant("nodesc,terse"))
    assert nodesc[-1] == " ".join([e2e1.NODESC, e2e1.TERSE])
    with pytest.raises(SystemExit, match="short"):  # a repository the host bind would still show under its long path
        e2e1.sandbox_cmd(Path("/opt/x/repo"), tmp_path, tmp_path / "s.log", "claude", 1, tmp_path, True)
    with pytest.raises(SystemExit, match="short"):  # Codex r2 #1: the home bind would show it too
        e2e1.sandbox_cmd(tmp_path / "repo", tmp_path, tmp_path / "s.log", "claude", 1, tmp_path, True)
    with pytest.raises(SystemExit, match="short"):  # Codex r3 #2: SHORT would cover the work directory
        e2e1.sandbox_cmd(Path(e2e1.SHORT, "j/repo"), Path(e2e1.SHORT, "j/home"), Path(e2e1.SHORT, "j/s.log"), "claude", 1,
                         tmp_path, True)
    both = e2e1.claude_cmd("claude", "p", tmp_path / "s.log", ("run", "terse"))
    assert both[both.index("--append-system-prompt") + 1] == e2e1.TERSE and "Bash(python3:*)" in both
    assert "bypassPermissions" not in both and cmd_tools(both) == "Bash,Read,Edit"
    assert e2e1.parse_variant("") == () and e2e1.parse_variant("terse,run") == ("run", "terse")
    with pytest.raises(SystemExit):
        e2e1.parse_variant("run,fast")


def cmd_tools(cmd):
    return cmd[cmd.index("--tools") + 1]


@pytest.mark.skipif(not e2e1.shutil.which("bwrap"), reason="no bubblewrap")
def test_sandbox_confines_writes_and_the_network(tmp_path):
    # G372 (Codex r1 / r3): code the agent runs can write only under the throwaway directory, cannot read the real
    # home, and reaches no host service: only the relayed port answers
    import http.server
    import os
    import socket
    import subprocess
    import threading
    import tempfile
    work, outside, sock = tmp_path / "work", tmp_path / "outside", Path(tempfile.mkdtemp(prefix="e2e1-"))
    repo, home, other_repo = work / "repo_a", work / "home", work / "repo_b"
    for d in (repo, home, other_repo, outside):
        d.mkdir(parents=True)
    relay = e2e1.beside("net_relay")
    e2e1.shutil.copy(ROOT / "research/n5/results/claude_backend/e2e1/net_relay.py", work / "net_relay.py")

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("content-length", "5")
            self.end_headers()
            self.wfile.write(b"hello")

        def log_message(self, *a):
            pass

    proxy, other = (http.server.ThreadingHTTPServer(("127.0.0.1", 0), H) for _ in range(2))
    for s in (proxy, other):
        threading.Thread(target=s.serve_forever, daemon=True).start()
    unix = relay.serve_unix(str(sock / "proxy.sock"), proxy.server_address[1])
    box = e2e1.sandbox_cmd(repo, home, work / "strace_a.log", "/usr/bin/true", proxy.server_address[1], sock)

    def sh(script):
        return subprocess.run([*box, "sh", "-c", script], cwd=repo, capture_output=True, text=True, timeout=60)

    get = "python3 -c 'import sys, urllib.request as u; print(u.urlopen(\"http://127.0.0.1:%d/\", timeout=5).read())'"
    try:
        assert sh(f"echo ok > in && touch {home}/h && test -e /usr/bin/python3").returncode == 0
        assert (repo / "in").read_text() == "ok\n" and (home / "h").exists()
        assert sh(f"touch {other_repo}/x {work}/x").returncode != 0 and not (other_repo / "x").exists()  # r4 #3
        assert sh(f"touch {outside}/x").returncode != 0 and not (outside / "x").exists()
        assert sh(f"ls {Path.home()}/.ssh {Path.home()}/.claude").returncode != 0
        assert sh("touch /usr/x /var/tmp/x /models/x").returncode != 0
        assert "hello" in sh(get % proxy.server_address[1]).stdout  # the relayed proxy
        r = sh(get % other.server_address[1])  # any other host loopback service
        assert r.returncode != 0 and "hello" not in r.stdout
        assert sh("exit 7").returncode == 7  # the relay passes the command's status
        # G378 a: the short bind shows the repository at SHORT only, and nothing else opens
        short = e2e1.sandbox_cmd(repo, home, work / "strace_a.log", "/usr/bin/true", proxy.server_address[1], sock, True)
        r = subprocess.run([*short, "sh", "-c", f"pwd && echo s > short_in && ! test -e {repo} && ! touch {outside}/y "
                            f"{other_repo}/y /usr/y && " + get % proxy.server_address[1]], cwd=repo,
                           capture_output=True, text=True, timeout=60)
        assert r.returncode == 0 and r.stdout.startswith(e2e1.SHORT + "\n") and "hello" in r.stdout, r.stderr
        assert (repo / "short_in").read_text() == "s\n" and not (outside / "y").exists()
        assert not (other_repo / "y").exists()
        r = subprocess.run([*short, "sh", "-c", get % other.server_address[1]], cwd=repo, capture_output=True, text=True,
                           timeout=60)
        assert r.returncode != 0 and "hello" not in r.stdout
        assert sh("touch /tmp/e2e1/x; rm /tmp/e2e1/proxy.sock").returncode != 0 and (sock / "proxy.sock").exists()
        host = socket.socket(socket.AF_UNIX)  # r5 #1: a host service's pathname socket
        host.bind(f"/var/tmp/e2e1_test_{os.getpid()}.sock")
        host.listen(1)
        try:
            r = sh("python3 -c 'import socket; socket.socket(socket.AF_UNIX).connect(\"%s\")'" % host.getsockname())
            assert r.returncode != 0
        finally:
            host.close()
            Path(f"/var/tmp/e2e1_test_{os.getpid()}.sock").unlink()
    finally:
        unix.close()
        e2e1.shutil.rmtree(sock, ignore_errors=True)
        proxy.shutdown()
        other.shutdown()


def test_e2e2_suite_keeps_its_continuity_subset_first():
    # N5 G382: the 12 tasks of the first E2E-2 suite are unchanged and first in the 32-task one, so a run of the
    # larger suite compares with the recorded 12-task runs (their suite_sha256) on that subset
    suite = e2e1.e2e2_tasks()
    names = [t["name"] for t in suite.TASKS]
    assert len(names) == len(set(names)) == 32
    assert suite.CONTINUITY == tuple(names[:12]) == (
        "slugify", "median", "lru", "csvreport", "roman", "paginate", "rename", "intervals", "config", "inventory",
        "wordfreq", "flatten")
    assert suite.CONTINUITY_SHA256 == "05609ab9ab3eaa78fb4e1ce45b386b1c56fcbfe361d493dfb9712cbd380dcec3"
    assert suite.SUITE_SHA256 == suite.suite_sha256(suite.TASKS) != suite.CONTINUITY_SHA256


def test_score_reports_the_interval_and_the_continuity_subset():
    # N5 G382: 8 and 10 of 12 are not separable (the intervals overlap); the larger suite reports the old 12 apart
    assert e2e1.wilson95(0, 0) == [0.0, 0.0]
    lo8, hi8 = e2e1.wilson95(8, 12)
    lo10, hi10 = e2e1.wilson95(10, 12)
    assert (lo8, hi8) == (0.391, 0.862) and (lo10, hi10) == (0.552, 0.953) and lo10 < hi8
    tasks = [{"name": n, "success": ok, "wall_s": 10.0, "turns": [{"output_tokens": 5, "prompt_tokens": 7}]}
             for n, ok in (("a", True), ("b", False), ("c", True))] + [{"name": "d", "skipped": "run budget spent"}]
    s = e2e1.score(tasks, ("a", "b"))
    assert (s["tasks"], s["passed"], s["completion_ci95"]) == (4, 2, e2e1.wilson95(2, 4))
    assert s["continuity"] == e2e1.score(tasks[:2]) and s["continuity"]["passed"] == 1
    assert "continuity" not in e2e1.score(tasks)
    # only a run holding the whole earlier suite and more reports it (Codex G382 r1)
    suite = e2e1.e2e2_tasks()
    names = [t["name"] for t in suite.TASKS]
    assert e2e1.continuity_of(suite, names) == suite.CONTINUITY
    assert e2e1.continuity_of(suite, names[1:]) == e2e1.continuity_of(suite, names[:12]) == ()
    assert e2e1.continuity_of(None, names) == ()


def test_30b_window_and_rope_sidecar(tmp_path, monkeypatch):
    """N5 G378 e: the 30B serves the 24,576 window through the RoPE sidecar; the llama.cpp reference keeps its own."""
    assert (e2e1.max_len("30b"), e2e1.max_len("llama30b"), e2e1.max_len("7b")) == (24576, 8192, e2e1.MAX_LEN_7B)

    class Launched(Exception):
        pass

    def popen(cmd, **kw):
        raise Launched(cmd, kw["env"])

    monkeypatch.setattr(e2e1.subprocess, "Popen", popen)
    for engine, flag, window in (("30b", "--max-len", "24576"), ("llama30b", "-c", "8192")):
        with pytest.raises(Launched) as x:
            e2e1.start_server(engine, tmp_path, 1, "")
        cmd, env = x.value.args
        assert cmd[cmd.index(flag) + 1] == window
        assert env.get("CARTHAGE_ROPE_TABLE") == (str(e2e1.ROPE_30B) if engine == "30b" else None)
    assert e2e1.ROPE_30B.name == "qwen3-coder-30b-a3b-w4g128.rope32768.bin"


@pytest.mark.skipif(not e2e1.shutil.which("zsh"), reason="no zsh")
def test_zshenv_orders_the_tool_grep(tmp_path):
    """N5 G384: the throwaway home's .zshenv adds --sort to the grep function a later-sourced snapshot defines."""
    home = tmp_path / "home"
    e2e1.claude_env(home, 1)
    assert (home / ".zshenv").read_text() == e2e1.ZSHENV
    snap = tmp_path / "snap.sh"  # the shape of Claude Code 2.1.322's shell snapshot
    snap.write_text('unalias -a 2>/dev/null || true\nfunction grep {\n  echo ugrep -G --ignore-files --hidden "$@"\n}\n'
                    'function find {\n  echo bfs "$@"\n}\n')
    out = subprocess.run(["zsh", "-c", f"source {snap} && eval 'grep -r x . | cat; grep y; find .'"],
                         env={"HOME": str(home), "PATH": os.environ["PATH"]}, capture_output=True, text=True, check=True)
    assert out.stdout.splitlines() == ["ugrep -G --sort --ignore-files --hidden -r x .",
                                       "ugrep -G --sort --ignore-files --hidden y", "bfs ."]


def test_qz_compare_tells_rows_apart_past_the_snippet():
    spec = importlib.util.spec_from_file_location("qz_compare", ROOT / "research/n5/results/n32/qz_compare.py")
    assert spec and spec.loader
    qz = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(qz)
    t = {"text": "same", "text_sha256": "a", "tool_uses": [], "prompt_tokens": 5, "output_tokens": 2,
         "stop_reason": "end_turn", "wall_s": 1.0, "decode_tok_s": 20.0}
    old = {k: v for k, v in t.items() if k != "text_sha256"}  # a row recorded before the digest
    assert qz.first_diff([t], [dict(t)]) == "" and qz.first_diff([t], [old], legacy=True) == ""
    assert qz.first_diff([t], [old]) == "turn 0 text_sha256 missing"
    res = [{"request": {"tool_results": [{"is_error": False, "content": c}]}, **t} for c in ("a.py b.py", "b.py a.py")]
    assert qz.first_diff([res[0]], [res[1]]) == "turn 0 tool_results" and qz.first_diff([res[0]], [res[0]]) == ""
    assert qz.first_diff([t], [dict(t, text_sha256="b")]) == "turn 0 text_sha256"
    assert qz.first_diff([t, t], [t]) == "2 turns against 1"
    assert qz.compare("x", {"a": [t]}, {"a": [dict(t)]}) is True
    assert qz.compare("x", {"a": [t]}, {"a": [dict(t, output_tokens=3)]}) is False
    assert qz.compare("x", {"a": [t], "b": [t]}, {"a": [t]}) is False


def test_g442_the_key_is_a_bearer_token():
    """N5 G442: as ANTHROPIC_API_KEY the key is a question on first use (No preselected) and, answered No, the client
    uses the stored subscription login; as ANTHROPIC_AUTH_TOKEN it is never asked (cc_trace runs s1-s5)."""
    env = e2e1.client_env(1, "k" * 40, 24576)
    assert env["ANTHROPIC_AUTH_TOKEN"] == "k" * 40 and "ANTHROPIC_API_KEY" not in env


def test_g408_the_alias_lets_the_client_read_the_window():
    """With a name starting with claude- the client ignores CLAUDE_CODE_MAX_CONTEXT_TOKENS (cc_trace claudealias)."""
    env = e2e1.client_env(1, "k", 24576)
    assert not e2e1.ALIAS.startswith("claude-")
    assert env["ANTHROPIC_MODEL"] == env["ANTHROPIC_SMALL_FAST_MODEL"] == e2e1.ALIAS
    assert int(env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"]) == e2e1.MAX_TOKENS_CAP


@pytest.mark.parametrize("window", [13611, 16384, 24576, 32768])
def test_g408_declared_window(window):
    """The client compacts when usage reaches D - max_out - 13,000 (cc_trace f1-f5): that point T leaves the summary
    request (T + the instruction) its whole reply in the window."""
    d, out = e2e1.declared_window(window), e2e1.MAX_TOKENS_CAP
    assert d is not None
    t = d - out - e2e1.CLIENT_COMPACT_MARGIN
    assert t + e2e1.SUMMARY_INSTRUCTION_TOKENS + e2e1.CLIENT_LATE_TOKENS + out == window
    # after a summary and one capped tool result the next request is under T again (no thrash)
    cap = e2e1.tool_result_cap(window)
    assert cap and t > e2e1.FIRST_REQUEST_TOKENS + out + cap


def test_g408_declared_window_golden_and_bound():
    assert e2e1.declared_window(24576) == 24576 - 1293 - 535 + 13000
    # under the bound a summary would leave the next request over T again (cc_trace D 8,192: 'Autocompact is
    # thrashing'): no proactive compaction, the server's refusal (G407) is the path
    for window in (4096, 8192, 10240, 13610):
        assert e2e1.declared_window(window) is None


def test_g408_summary_instruction_count():
    """SUMMARY_INSTRUCTION_TOKENS is the 30B tokenizer's count of the captured instruction (Claude Code 2.1.322)."""
    tok = pytest.importorskip("tokenizers")
    path = e2e1.TOKDIR_30B / "tokenizer.json"
    if not path.exists():
        pytest.skip(f"{path} is not on this host")
    text = (ROOT / "research/n5/results/claude_backend/cc_trace/summary_instruction.txt").read_text()
    n = len(tok.Tokenizer.from_file(str(path)).encode(text, add_special_tokens=False).ids)
    assert n == e2e1.SUMMARY_INSTRUCTION_TOKENS


def test_g413_tool_results_are_capped_to_fit_after_a_summary():
    env = e2e1.client_env(1, "k", 24576)
    cap = e2e1.tool_result_cap(24576)
    assert cap == 24576 - 4096 - 1293 - 535 - 1178 - 4096 - 1 == 13377
    assert env["CLAUDE_CODE_FILE_READ_MAX_OUTPUT_TOKENS"] == env["BASH_MAX_OUTPUT_LENGTH"] == str(cap)
    small = e2e1.client_env(1, "k", 8192)
    assert "CLAUDE_CODE_FILE_READ_MAX_OUTPUT_TOKENS" not in small and "BASH_MAX_OUTPUT_LENGTH" not in small


def test_g422_rows_are_compared_at_equal_expert_cache_blocks():
    base = {"engine": "30b", "model_sha256": "m", "server_sha256": "s",
            "server_startup": {"max_len": 24576, "expert_cache_blocks": 1015, "device_before_load_mib": 57.8}}
    assert e2e1.comparable(base, json.loads(json.dumps(base))) == []
    other = json.loads(json.dumps(base))
    other["server_startup"].update(expert_cache_blocks=973, device_before_load_mib=158.0)
    why = e2e1.comparable(base, other)
    assert len(why) == 1 and "expert_cache_blocks 1015 != 973" in why[0] and "158.0" in why[0]
    assert e2e1.comparable(base, dict(base, server_sha256="t")) == ["server_sha256 differs"]


def test_g443_the_llama_build_and_its_arguments_are_settable(tmp_path, monkeypatch):
    """N5 G443: the Qwen3.6 / KAT rows run another llama.cpp build with --n-cpu-moe and template arguments."""
    class Launched(Exception):
        pass

    def popen(cmd, **kw):
        raise Launched(cmd)

    monkeypatch.setattr(e2e1.subprocess, "Popen", popen)
    monkeypatch.setattr(e2e1, "LLAMA_SERVER", tmp_path / "llama-server")
    monkeypatch.setattr(e2e1, "LLAMA_ARGS", ["--n-cpu-moe", "30", "--reasoning-budget", "0"])
    with pytest.raises(Launched) as x:
        e2e1.start_server("llama30b", tmp_path, 1, "")
    cmd = x.value.args[0]
    assert str(tmp_path / "llama-server") in cmd and cmd[-4:] == ["--n-cpu-moe", "30", "--reasoning-budget", "0"]


def test_g567_prompt_tokens_without_the_carthage_counters():
    # a llama.cpp row: no carthage_* metric, the prompt is stated in message_start's usage only
    r = e2e1.turn_record(0.1, 200, frames(), {}, BODY)
    assert r["prompt_tokens"] == 1124 and r["prompt_tokens_source"] == "message_start usage"
    # a row with the counter keeps it, and keeps its record's keys (the mutant: usage always wins)
    r = e2e1.turn_record(0.1, 200, frames(), delta(prompt=1200), BODY)
    assert r["prompt_tokens"] == 1200 and "prompt_tokens_source" not in r
    assert "prompt_tokens_source" not in e2e1.turn_record(0.1, 200, frames(), delta(), BODY)
    assert e2e1.turn_record(0.0, 400, [], {}, BODY)["prompt_tokens"] == 0


def test_g568_server_and_tokenizer_overrides():
    code = ("import importlib.util, sys; s = importlib.util.spec_from_file_location('e2e1', sys.argv[1]); "
            "m = importlib.util.module_from_spec(s); s.loader.exec_module(m); print(m.SERVER); print(m.TOKDIR)")
    path = str(ROOT / "research/n5/results/claude_backend/e2e1/e2e1.py")
    env = {k: v for k, v in os.environ.items() if k not in ("E2E1_SERVER", "E2E1_TOKDIR")}
    plain = subprocess.run([e2e1.sys.executable, "-c", code, path], capture_output=True, text=True, env=env, check=True)
    assert plain.stdout.split() == [str(ROOT / "build/carthage-server"), str(ROOT / "models/hf/Qwen2.5-1.5B-Instruct")]
    over = subprocess.run([e2e1.sys.executable, "-c", code, path], capture_output=True, text=True, check=True,
                          env={**env, "E2E1_SERVER": "/opt/b/carthage-server", "E2E1_TOKDIR": "/opt/tok"})
    assert over.stdout.split() == ["/opt/b/carthage-server", "/opt/tok"]


class FakeClient:
    returncode = 0
    pid = 0

    def __init__(self, *a, **k):
        pass

    def communicate(self, timeout=None):
        return json.dumps({"result": "done", "num_turns": 1}), ""


def test_g564_an_unscored_session_runs_no_check(tmp_path, monkeypatch):
    import threading
    import types
    called = []
    monkeypatch.setattr(e2e1.subprocess, "Popen", FakeClient)
    monkeypatch.setattr(e2e1, "sandbox_cmd", lambda *a, **k: [])
    monkeypatch.setattr(e2e1, "check_hidden", lambda *a: called.append("hidden") or (True, "h"))
    monkeypatch.setattr(e2e1, "check_task", lambda *a: called.append("task") or (True, "t"))
    proxy = types.SimpleNamespace(task="", port=1, lock=threading.Lock(), turns=[])
    args = ("t", "p", tmp_path, tmp_path, {"HOME": str(tmp_path)}, "claude", proxy, tmp_path, 5.0)
    row = e2e1.run_task(*args, scored=False)
    assert called == [] and row["success"] is None and row["why"] == "not scored" and row["claude"]["result"] == "done"
    assert e2e1.run_task(*args, hidden={"hidden": {}, "files": {}}, scored=False)["success"] is None and called == []
    assert e2e1.run_task(*args)["why"] == "t" and e2e1.run_task(*args, hidden={})["why"] == "h"
    assert called == ["task", "hidden"]  # the scored modes are as before


def test_g564_the_bring_up_is_torn_down_on_every_exit(tmp_path, monkeypatch):
    made = []

    def fake_server(engine, work, port, fake_text):
        p = subprocess.Popen([e2e1.sys.executable, "-c", "import time; time.sleep(60)"])
        made.append(p)
        (work / "server.log").write_text("")
        return p, ["server", str(port)], work / "server.log"

    monkeypatch.setattr(e2e1, "start_server", fake_server)
    with pytest.raises(RuntimeError, match="mid-row"):
        with e2e1.stack("fake", tmp_path, "", "claude") as st:
            sock, port = st.sock, st.proxy.port
            assert sock.is_dir() and (tmp_path / "net_relay.py").exists() and st.cmd[0] == "server"
            assert st.env(tmp_path / "h")["ANTHROPIC_BASE_URL"].endswith(f":{port}")
            raise RuntimeError("mid-row")
    assert made[0].poll() is not None and not sock.exists() and st.server_rc is None and st.peak_vram_mib is None
    with e2e1.stack("fake", tmp_path, "", "claude") as st:  # a server that died by itself is told apart
        made[1].kill()
        made[1].wait()
    assert st.server_rc is not None


def _server_maker(made):
    def fake_server(engine, work, port, fake_text):
        p = subprocess.Popen([e2e1.sys.executable, "-c", "import time; time.sleep(60)"])
        made.append(p)
        (work / "server.log").write_text("")
        return p, ["server", str(port)], work / "server.log"
    return fake_server


def test_a_server_that_exits_during_the_teardown_is_told_apart(tmp_path, monkeypatch):
    made = []

    class Sampler:  # the device-memory sampler, whose close is where the server exits: after the teardown's first look
        def window(self):
            return None

        def close(self):
            made[-1].kill()
            made[-1].wait()
            return 7

    monkeypatch.setattr(e2e1, "start_server", _server_maker(made))
    monkeypatch.setattr(e2e1, "VramSampler", Sampler)
    with e2e1.stack("7b", tmp_path, "", "claude") as st:
        assert made[0].poll() is None and st.vram is not None
    assert st.server_rc is not None and st.peak_vram_mib == 7


@pytest.mark.parametrize("where", ["Proxy", "relay copy", "mkdtemp", "serve_unix"])
def test_a_bring_up_that_fails_after_the_server_started_stops_the_server(tmp_path, monkeypatch, where):
    from types import SimpleNamespace
    made = []

    def boom(*a, **k):
        raise OSError(f"{where} failed")

    monkeypatch.setattr(e2e1, "start_server", _server_maker(made))
    if where == "Proxy":
        monkeypatch.setattr(e2e1, "Proxy", boom)
    elif where == "relay copy":
        monkeypatch.setattr(e2e1.shutil, "copy", boom)
    elif where == "mkdtemp":
        monkeypatch.setattr(e2e1.tempfile, "mkdtemp", boom)
    else:
        monkeypatch.setattr(e2e1, "beside", lambda name: SimpleNamespace(serve_unix=boom))
    with pytest.raises(OSError, match=where):
        with e2e1.stack("fake", tmp_path, "", "claude"):
            pass
    made[0].wait(10)
    assert made[0].poll() is not None


def test_a_server_that_exits_while_it_loads_is_a_start_up_failure(tmp_path, monkeypatch):
    class Dead:
        returncode = 1

        def __init__(self, *a, **k):
            pass

        def poll(self):
            return 1

    monkeypatch.setattr(e2e1.subprocess, "Popen", Dead)
    with pytest.raises(e2e1.ServerStartFailure, match="exited rc 1") as e:
        e2e1.start_server("fake", tmp_path, e2e1.free_port(), "x")
    assert isinstance(e.value, SystemExit) and vars(e.value)["cmd"][0] == str(e2e1.SERVER)


def test_the_vram_sampler_gives_each_window_its_own_peak(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr(e2e1.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=""))  # no reading, no GPU query
    s = e2e1.VramSampler()
    s.record([1500])
    assert s.window() == 1500 and s.window() is None
    s.record([900, 1200])
    s.record([1000])
    assert s.window() == 1200 and s.close() == 1500


def test_a_server_that_never_answers_and_ignores_sigterm_is_killed_and_reaped_before_the_failure(tmp_path, monkeypatch):
    import sys
    real = subprocess.Popen
    made = []
    deaf = ("import signal, sys, time\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\nprint('up', flush=True)\n"
            "time.sleep(120)\n")

    def popen(cmd, **k):  # the server's command replaced by one that never answers /healthz and ignores SIGTERM
        p = real([sys.executable, "-c", deaf], stdout=subprocess.PIPE, stderr=k.get("stderr"), env=k.get("env"))
        assert p.stdout and p.stdout.readline() == b"up\n"  # its handler is set before the first poll
        made.append(p)
        return p

    monkeypatch.setattr(e2e1.subprocess, "Popen", popen)
    monkeypatch.setattr(e2e1.time, "sleep", lambda s: None)
    monkeypatch.setattr(e2e1, "SERVER_STOP_S", 1.0, raising=False)
    try:
        with pytest.raises(e2e1.ServerStartFailure, match="no /healthz"):
            e2e1.start_server("fake", tmp_path, e2e1.free_port(), "x")
        assert made[0].returncode == -9  # killed and reaped when the failure is raised: it holds no device memory
    finally:
        for p in made:
            if p.poll() is None:
                p.kill()
                p.wait()


DEAF = ("import signal, sys, time\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\nprint('up', flush=True)\n"
        "time.sleep(120)\n")


def _deaf_server_maker(made):
    """A server that ignores SIGTERM (its handler set before stack() gets it)."""
    def fake_server(engine, work, port, fake_text):
        p = subprocess.Popen([e2e1.sys.executable, "-c", DEAF], stdout=subprocess.PIPE)
        assert p.stdout and p.stdout.readline() == b"up\n"
        made.append(p)
        (work / "server.log").write_text("")
        return p, ["server", str(port)], work / "server.log"
    return fake_server


@pytest.mark.parametrize("failing", ["nothing", "proxy.close"])
def test_the_teardown_kills_and_reaps_a_server_that_ignores_sigterm(tmp_path, monkeypatch, failing):
    from types import SimpleNamespace
    made = []
    monkeypatch.setattr(e2e1, "start_server", _deaf_server_maker(made))
    monkeypatch.setattr(e2e1, "SERVER_STOP_S", 1.0)
    if failing == "proxy.close":
        def broken(*a, **k):
            raise OSError("proxy.close failed")
        monkeypatch.setattr(e2e1, "Proxy", lambda port, log: SimpleNamespace(port=port, close=broken))
    try:
        if failing == "nothing":
            with e2e1.stack("fake", tmp_path, "", "claude"):
                pass
        else:
            with pytest.raises(OSError, match="proxy.close failed"):
                with e2e1.stack("fake", tmp_path, "", "claude"):
                    pass
        assert made[0].returncode == -9  # killed and reaped before stack() returned: it holds no device memory
    finally:
        for p in made:
            if p.poll() is None:
                p.kill()
                p.wait()

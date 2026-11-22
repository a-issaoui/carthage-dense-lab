"""Unit tests of the E2E-1 harness (research/n5/results/claude_backend/e2e1/e2e1.py): CPU only, no server, no claude."""
import importlib.util
import json
import hashlib
import os
import subprocess
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("e2e1", ROOT / "research/n5/results/claude_backend/e2e1/e2e1.py")
assert SPEC and SPEC.loader
e2e1 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(e2e1)
REAL_LOCK_CHECK = e2e1.gpu_lock_held


@pytest.fixture(autouse=True)
def _lock_held_for_mocked_starts(monkeypatch):
    """The tests that start a real engine mock its process (Popen) and run without the GPU lock: they stand in for a
    row under `measuring_lock.py run`. The lock rule itself is tested with the real check (test_lock_*)."""
    monkeypatch.setattr(e2e1, "gpu_lock_held", lambda: True)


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
    assert r["request"]["tool_results"] == [{"is_error": True, "id": "t", "content": "a.py",
                                             "sha256": hashlib.sha256(b'"a.py"').hexdigest()}]
    # G705: the request's hash moves with any byte the model is asked, also past a snippet's cut
    long = dict(BODY, messages=[BODY["messages"][0], {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "t", "content": "x" * 5000 + "1"}]}])
    r1 = e2e1.turn_record(0.1, 200, frames(), delta(), long)["request"]
    long2 = json.loads(json.dumps(long).replace("x1", "x2"))
    r2 = e2e1.turn_record(0.1, 200, frames(), delta(), long2)["request"]
    assert r1["tool_results"][0]["content"] == r2["tool_results"][0]["content"]  # the snippets cannot tell
    assert r1["tool_results"][0]["sha256"] != r2["tool_results"][0]["sha256"] and r1["sha256"] != r2["sha256"]
    assert r1["sha256"] == e2e1.turn_record(0.1, 200, frames(), delta(), json.loads(json.dumps(long)))["request"]["sha256"]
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


def test_every_leak_needle_has_a_substitution(tmp_path, monkeypatch):
    """G743: a finished row was refused because a tool result named the directory above the work directory."""
    monkeypatch.setenv("USER", "bob")
    work = tmp_path / "row" / "row"
    subs = e2e1.path_subs(work)
    assert [len(a) for a, _ in subs] == sorted((len(a) for a, _ in subs), reverse=True) and all(a for a, _ in subs)
    text = f"ls {work.parent}\n{work}/repo {Path.home()}/x {Path.home().name} bob {e2e1.ROOT}/tools"
    out = e2e1.scrub(text, subs)
    assert e2e1.leaks(out, e2e1.leak_needles(work)) == []
    assert out.startswith("ls <scratch>\n<work>/repo <home>/x <user> <user> <repo-root>/tools")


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
    # N5 G763: the totals after the last request go into the run file, so a decision rule can name a counter
    assert proxy.metrics_end == {"carthage_prompt_tokens_total": 2248.0, "carthage_prompt_reused_tokens_total": 2048.0,
                                 "carthage_ttft_seconds_sum": 5.0, "carthage_ttft_seconds_count": 2.0}
    assert e2e1.end_counters({"carthage_a_total": 3.0, 'carthage_h_bucket{le="1"}': 2.0, "process_x": 1.0,
                              'carthage_r_total{reason="x"}': 0.0}) == {"carthage_a_total": 3, 'carthage_r_total{reason="x"}': 0}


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
    short = e2e1.claude_cmd("claude", "p", tmp_path / "s.log", ("short",))  # N5 G635: git -C on SHORT only
    assert [x for x in short if x not in base] == [r for r in e2e1.git_read_rules(True) if e2e1.SHORT in r]
    assert [x for x in short if x not in e2e1.git_read_rules(True)] == [x for x in base if x not in e2e1.git_read_rules(True)]
    free = e2e1.claude_cmd("claude", "p", tmp_path / "s.log", e2e1.parse_variant("free,terse,verify"))  # G378 g
    assert free[free.index("--permission-mode") + 1] == "bypassPermissions" and "--allowedTools" not in free
    assert free[-1] == " ".join([e2e1.TERSE, e2e1.VERIFY]) and cmd_tools(free) == "Bash,Read,Edit"
    assert e2e1.parse_variant("terse,terse,short") == ("short", "terse")
    hint = e2e1.claude_cmd("claude", "p", tmp_path / "s.log", e2e1.parse_variant("run,short,terse,hint"))  # G390
    assert hint[-1] == " ".join([e2e1.HINT, e2e1.TERSE]) and \
        [x for x in hint if x not in both_base(tmp_path) and x not in e2e1.git_read_rules(True)] == [hint[-1]]
    # G461: 'nohdr' is an environment switch only (no flag, no text); 'nodesc' is one sentence
    nohdr = e2e1.claude_cmd("claude", "p", tmp_path / "s.log", e2e1.parse_variant("run,short,terse,nohdr"))
    assert nohdr == e2e1.claude_cmd("claude", "p", tmp_path / "s.log", e2e1.parse_variant("run,short,terse"))
    assert e2e1.variant_env(("nohdr", "run")) == {"CLAUDE_CODE_ATTRIBUTION_HEADER": "0"} and e2e1.variant_env(("run",)) == {}
    nodesc = e2e1.claude_cmd("claude", "p", tmp_path / "s.log", e2e1.parse_variant("nodesc,terse"))
    assert nodesc[-1] == " ".join([e2e1.NODESC, e2e1.TERSE])
    with pytest.raises(SystemExit, match="short"):  # a repository the host bind would still show under its long path
        e2e1.sandbox_cmd(Path("/usr/x/repo"), tmp_path, tmp_path / "s.log", "claude", 1, tmp_path, True)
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
        # G740 (1): /tmp keeps REPO_TIME after the client writes a temporary file, and that file lands in TMPDIR
        r = sh('f=$(mktemp) && echo "$f" && stat -c %Y /tmp')
        assert r.returncode == 0 and r.stdout.split() == [r.stdout.split()[0], str(e2e1.REPO_TIME)], r
        assert r.stdout.startswith(e2e1.BOX_TMPDIR + "/"), r.stdout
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

    def fake_server(engine, work, port, fake_text, thinking="off"):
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
    def fake_server(engine, work, port, fake_text, thinking="off"):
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
    def fake_server(engine, work, port, fake_text, thinking="off"):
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


# ---------------------------------------------------------------- N5 G621 a / c: the KAT engine; G622 a / b

class Launched(Exception):
    pass


def _launch(monkeypatch, tmp_path, engine="kat", thinking="off", has_flag=True):
    """start_server up to its Popen: (cmd, env, the flag probes made)."""
    def popen(cmd, **kw):
        raise Launched(cmd, kw["env"])

    probed = []
    monkeypatch.setattr(e2e1.subprocess, "Popen", popen)
    monkeypatch.setattr(e2e1, "SERVER", Path(os.path.realpath(e2e1.sys.executable)))  # an ELF, as the server is
    monkeypatch.setattr(e2e1, "has_flag", lambda server, flag: probed.append(flag) or has_flag)
    with pytest.raises(Launched) as x:
        e2e1.start_server(engine, tmp_path, 1, "", thinking=thinking)
    return (*x.value.args, probed)


def test_g621_the_kat_engine_starts_the_real_server_on_the_kat_file_with_its_own_flags(tmp_path, monkeypatch):
    # inherited knobs are dropped (the 30B's RoPE table, the expert-fit workaround), the KAT ones are set by name
    for k, v in (("CARTHAGE_ROPE_TABLE", "/x.rope"), ("CARTHAGE_EXPERT_GPU_MB", "1674"), ("CARTHAGE_NE1", "1"),
                 ("CARTHAGE_Q35_LAYOUT", "0"), ("CARTHAGE_KV_ELASTIC", "0")):
        monkeypatch.setenv(k, v)
    cmd, env, probed = _launch(monkeypatch, tmp_path)
    assert cmd[:4] == ["setpriv", "--pdeathsig", "TERM", str(e2e1.SERVER)]
    for flag, value in (("--cbin", str(e2e1.CBIN_KAT)), ("--model-dir", str(e2e1.TOKDIR_KAT)),
                        ("--model-id", "kat-coder-v2.5-dev"), ("--model-alias", e2e1.ALIAS), ("--max-len", "32768"),
                        ("--reuse", "512"), ("--thinking", "off"), ("--max-tokens-cap", str(e2e1.MAX_TOKENS_CAP))):
        assert cmd.count(flag) == 1 and cmd[cmd.index(flag) + 1] == value, flag
    assert "--no-warm" in cmd and "--warm" not in cmd and "--messages-greedy" in cmd
    assert e2e1.CBIN_KAT == Path("/models/carthage-archive/cbin-kat-dev/kat-dev-g64s.cbin")
    assert e2e1.TOKDIR_KAT == Path("/models/carthage-archive/models/KAT-Coder-V2.5-Dev")
    assert {k: v for k, v in env.items() if k.startswith("CARTHAGE_")} == {"CARTHAGE_Q35_LAYOUT": "1"}
    assert env["VRAM_KILL_MB"] == "3600" and e2e1.max_len("kat") == 32768
    assert probed == ["--thinking"]
    # thinking left to the client: no flag, no probe
    cmd, _, probed = _launch(monkeypatch, tmp_path, thinking="client")
    assert "--thinking" not in cmd and probed == []
    # the 30B is as before: its RoPE table, no KAT layout, no thinking flag
    cmd, env, _ = _launch(monkeypatch, tmp_path, engine="30b")
    assert "--thinking" not in cmd and env["CARTHAGE_ROPE_TABLE"] == str(e2e1.ROPE_30B) and "CARTHAGE_Q35_LAYOUT" not in env


def test_g621_c_a_server_without_the_thinking_flag_is_refused_by_name_before_it_starts(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="--thinking") as e:
        _launch(monkeypatch, tmp_path, has_flag=False)
    assert not isinstance(e.value, e2e1.ServerStartFailure)  # a configuration error: no rerun, no process started
    with pytest.raises(ValueError, match="thinking"):
        e2e1.serve_kat(tmp_path / "key", 1, 24576, "on")


@pytest.mark.parametrize("out, known", [
    ('echo "carthage-server: unknown option $1" >&2; exit 2', False),  # today's build: no --help, no flag
    ("echo 'carthage-server: --model-dir and --cbin (or --fake-engine) are required' >&2; exit 2", False),
    ("echo '  --thinking-budget N   tokens'; echo 'no --thinking here'", False),  # a mention, not the option
    ("exit 1", False),
    ("printf 'options:\\n  --reuse R\\n  --thinking off|client   force the reply thinking off\\n'", True),
    ("printf '  --thinking=off\\n' >&2", True),
])
def test_g621_c_the_flag_is_known_only_from_an_option_line_of_the_servers_help(tmp_path, out, known):
    server = tmp_path / "server"
    server.write_text(f"#!/bin/sh\n[ \"$1\" = --help ] || exit 9\n{out}\n")
    server.chmod(0o755)
    assert e2e1.has_flag(server, "--thinking") is known


def test_g621_a_wrapper_is_refused_and_the_record_names_the_real_binary(tmp_path, monkeypatch):
    wrapper = tmp_path / "kat_server.sh"
    wrapper.write_text("#!/usr/bin/env bash\nexec carthage-server \"$@\"\n")
    wrapper.chmod(0o755)
    monkeypatch.setattr(e2e1, "SERVER", wrapper)
    monkeypatch.setattr(e2e1.subprocess, "Popen", lambda *a, **k: pytest.fail("a wrapper was started"))
    with pytest.raises(SystemExit, match="not an executable binary"):
        e2e1.start_server("kat", tmp_path, 1, "")
    real = Path(os.path.realpath(e2e1.sys.executable))
    link = tmp_path / "carthage-server"
    link.symlink_to(real)
    assert e2e1.server_binary(["setpriv", "--pdeathsig", "TERM", str(link), "--port", "1"]) == real
    assert e2e1.server_binary([str(link), "--port", "1"]) == real
    assert e2e1.is_binary(real) and not e2e1.is_binary(wrapper)


def _cbin(path, header, blob=b"\x01" * 1000):
    import struct
    head = json.dumps(header).encode()
    pad = -(16 + len(head)) % 256
    path.write_bytes(b"CBIN0001" + struct.pack("<Q", len(head)) + head + b"\0" * pad + blob)
    return path


def test_g621_g603g_the_model_digest_is_the_converters_or_hashed_once_and_cached(tmp_path, monkeypatch):
    cache = tmp_path / "cache" / "model_sha256.json"
    blob = b"\x01" * 1000
    digest = hashlib.sha256(blob).hexdigest()
    header = {"format": "x", "blob_sha256": digest}
    cbin = _cbin(tmp_path / "kat.cbin", header, blob)
    monkeypatch.setattr(e2e1, "file_sha256", lambda p: pytest.fail(f"{p} was hashed whole"))
    blobs = []
    real_blob = e2e1.blob_sha256
    monkeypatch.setattr(e2e1, "blob_sha256", lambda p: blobs.append(p) or real_blob(p))
    # Codex round 5: the declared digest is verified against the blob once, then the verified result is cached
    d = e2e1.model_digest(cbin, cache)
    assert d["sha256"] == digest and "converter" in d["source"] and d["of"] == "the .cbin blob" and d["verified"] is True
    assert d["source"].startswith("the converter's blob_sha256, verified now") and blobs == [cbin]
    head = cbin.read_bytes()[:16 + len(json.dumps(header))]
    assert d["header_sha256"] == hashlib.sha256(head).hexdigest()
    again = e2e1.model_digest(cbin, cache)
    assert again["sha256"] == digest and again["verified"] is True and again["source"].startswith("cache") and blobs == [cbin]
    assert again["cache_key"] == ["path", "size", "mtime_ns", "ctime_ns", "inode"]
    # a header whose declared digest the blob does not hash to is refused, and nothing is cached for it
    liar = _cbin(tmp_path / "liar.cbin", {"format": "x", "blob_sha256": "ab" * 32}, blob)
    with pytest.raises(SystemExit, match="does not hash to"):
        e2e1.model_digest(liar, cache)
    assert str(liar.resolve()) not in cache.read_text()
    # a file without the converter's digest (another format, a placeholder or no field): hashed once, then cached
    calls = []
    monkeypatch.setattr(e2e1, "file_sha256", lambda p: calls.append(p) or hashlib.sha256(p.read_bytes()).hexdigest())
    for name, f in (("gguf", tmp_path / "m.gguf"), ("zero", tmp_path / "z.cbin"), ("none", tmp_path / "n.cbin")):
        if name == "gguf":
            f.write_bytes(b"GGUF" + b"\2" * 100)
        else:
            _cbin(f, {"format": "x", **({"blob_sha256": "0" * 64} if name == "zero" else {})})
        first, second = e2e1.model_digest(f, cache), e2e1.model_digest(f, cache)
        want = hashlib.sha256(f.read_bytes()).hexdigest()
        assert first["sha256"] == second["sha256"] == want and first["of"] == "the whole file", name
        assert first["source"].startswith("hashed now") and second["source"].startswith("cache"), name
        assert second["cache_key"] == ["path", "size", "mtime_ns", "ctime_ns", "inode"] and calls.count(f) == 1, name
    # a changed key (here the modification time) is hashed again
    f = tmp_path / "m.gguf"
    os.utime(f, ns=(1, 1))
    assert e2e1.model_digest(f, cache)["source"].startswith("hashed now") and calls.count(f) == 2
    entry = json.loads(cache.read_text())[-1]
    s = f.stat()
    assert entry["key"] == [str(f.resolve()), s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_ino]
    # an in-place rewrite of the same size that restores the modification time: the change time moves, so it is seen
    import time
    time.sleep(0.01)
    with f.open("r+b") as w:
        w.write(b"FUGG")
    os.utime(f, ns=(s.st_atime_ns, s.st_mtime_ns))
    assert (f.stat().st_size, f.stat().st_mtime_ns, f.stat().st_ino) == (s.st_size, s.st_mtime_ns, s.st_ino)
    d = e2e1.model_digest(f, cache)
    assert d["source"].startswith("hashed now") and d["sha256"] == hashlib.sha256(f.read_bytes()).hexdigest()


def test_g622_a_the_scorers_rule_is_one_function(tmp_path):
    files = {"m.py": "x = 1\n", "test_m.py": "import m\n"}
    r = tmp_path / "r"
    e2e1.make_repo(r, files)
    assert e2e1.edited(r, files, ["test_m.py", "m.py"]) == []
    (r / "test_m.py").write_text("import m\n# more\n")
    (r / "m.py").unlink()
    assert e2e1.edited(r, files, ["test_m.py", "m.py"]) == ["test_m.py", "m.py"]
    task = {"files": files, "hidden": {"test_m.py": None, "test_hidden_m.py": "import unittest\n"}}
    assert e2e1.check_hidden(task, r) == (False, "test_m.py was edited")
    # a symbolic link to a file that holds the original bytes is an edit too
    (tmp_path / "copy.py").write_text(files["test_m.py"])
    (r / "test_m.py").unlink()
    (r / "test_m.py").symlink_to(tmp_path / "copy.py")
    (r / "m.py").write_text(files["m.py"])
    assert (r / "test_m.py").read_bytes() == files["test_m.py"].encode()
    assert e2e1.edited(r, files, ["test_m.py", "m.py"]) == ["test_m.py"]
    assert e2e1.check_hidden(task, r) == (False, "test_m.py was edited")


def test_g622_a_a_symlinked_ancestor_of_a_protected_file_is_an_edit(tmp_path):
    """Codex round 2: the directory above a protected file replaced by a link to an in-repo copy of it, original bytes
    and all, is an edit (every component under the repository root is checked, never followed)."""
    files = {"pkg/m.py": "x = 1\n", "tests/test_m.py": "import m\n"}
    r = tmp_path / "r"
    for name, text in files.items():
        (r / name).parent.mkdir(parents=True, exist_ok=True)
        (r / name).write_text(text)
    assert e2e1.edited(r, files, ["tests/test_m.py"]) == []
    e2e1.shutil.copytree(r / "tests", r / "tests_copy")
    e2e1.shutil.rmtree(r / "tests")
    (r / "tests").symlink_to("tests_copy")
    assert (r / "tests/test_m.py").read_bytes() == files["tests/test_m.py"].encode()
    assert e2e1.edited(r, files, ["tests/test_m.py", "pkg/m.py"]) == ["tests/test_m.py"]
    task = {"files": files, "hidden": {"tests/test_m.py": None, "test_hidden_m.py": "import unittest\n"}}
    assert e2e1.check_hidden(task, r) == (False, "tests/test_m.py was edited")
    # a link above the repository root is not the tree's: a repository reached through one is judged as before
    (tmp_path / "via").symlink_to(r)
    (r / "tests").unlink()
    e2e1.shutil.move(r / "tests_copy", r / "tests")
    assert e2e1.edited(tmp_path / "via", files, ["tests/test_m.py"]) == []


def test_g622_b_a_read_only_session_is_passed_down_to_the_box(tmp_path, monkeypatch):
    import threading
    import types
    seen = []
    monkeypatch.setattr(e2e1.subprocess, "Popen", FakeClient)
    monkeypatch.setattr(e2e1, "sandbox_cmd", lambda *a, **k: seen.append(k.get("read_only")) or [])
    proxy = types.SimpleNamespace(task="", port=1, lock=threading.Lock(), turns=[])
    args = ("t", "p", tmp_path, tmp_path, {"HOME": str(tmp_path)}, "claude", proxy, tmp_path, 5.0)
    e2e1.run_task(*args, scored=False, read_only=True)
    e2e1.run_task(*args, scored=False)
    st = e2e1.Stack("fake", tmp_path, "claude", None, [], tmp_path / "log", 0.0, proxy, tmp_path)
    st.session("t", "p", tmp_path, {"HOME": str(tmp_path)}, 5.0, None, (), scored=False, read_only=True)
    assert seen == [True, False, True]


@pytest.mark.skipif(not e2e1.shutil.which("bwrap"), reason="no bubblewrap")
@pytest.mark.parametrize("short", [False, True])
def test_g622_b_a_read_only_session_cannot_change_the_tree(tmp_path, short):
    import tempfile
    work = Path(tempfile.mkdtemp(prefix="e2e1-ro-", dir="/var/tmp"))  # short: the repository must be under a hidden root
    sock = Path(tempfile.mkdtemp(prefix="e2e1-"))
    try:
        repo, home = work / "repo", work / "home"
        home.mkdir(parents=True)
        e2e1.make_repo(repo, {"calc.py": "x = 1\n", "test_calc.py": "import calc\n"})
        e2e1.shutil.copy(ROOT / "research/n5/results/claude_backend/e2e1/net_relay.py", work / "net_relay.py")
        before = {p.relative_to(repo): p.read_bytes() for p in repo.rglob("*") if p.is_file()}
        box = e2e1.sandbox_cmd(repo, home, work / "strace.log", "/usr/bin/true", 18080, sock, short, read_only=True)
        here = e2e1.SHORT if short else str(repo)
        for attempt in ("echo y > calc.py", "rm calc.py", "touch new.py", "mkdir d", "rm -rf .git",
                        f"echo y > {here}/test_calc.py"):
            r = subprocess.run([*box, "sh", "-c", attempt], cwd=repo, capture_output=True, text=True, timeout=60)
            assert r.returncode != 0, attempt
        r = subprocess.run([*box, "sh", "-c", f"cat {here}/calc.py && touch {home}/h"], cwd=repo, capture_output=True,
                           text=True, timeout=60)
        assert r.returncode == 0 and r.stdout == "x = 1\n" and (home / "h").exists(), r.stderr  # reads; HOME writable
        assert {p.relative_to(repo): p.read_bytes() for p in repo.rglob("*") if p.is_file()} == before
        # the mutant: the same session, writable, edits the tree
        box = e2e1.sandbox_cmd(repo, home, work / "strace.log", "/usr/bin/true", 18080, sock, short)
        assert subprocess.run([*box, "sh", "-c", "echo y > calc.py"], cwd=repo, timeout=60).returncode == 0
        assert (repo / "calc.py").read_text() == "y\n"
    finally:
        e2e1.shutil.rmtree(work, ignore_errors=True)
        e2e1.shutil.rmtree(sock, ignore_errors=True)


class _Up:
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


@pytest.mark.parametrize("runs, ok", [("the configured binary", True), ("another binary", False)])
def test_g621_a_the_running_executable_must_be_the_configured_binary(tmp_path, monkeypatch, runs, ok):
    """An ELF launcher that execve()s something else passes the file check: /proc/<pid>/exe is checked after start."""
    real_popen = subprocess.Popen
    started = []
    python = Path(os.path.realpath(e2e1.sys.executable))
    sleeper = [str(python), "-c", "import time; time.sleep(60)"] if ok else ["sleep", "60"]

    def popen(cmd, **kw):
        p = real_popen(sleeper, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        started.append(p)
        return p

    monkeypatch.setattr(e2e1.subprocess, "Popen", popen)
    monkeypatch.setattr(e2e1, "SERVER", python)
    monkeypatch.setattr(e2e1, "has_flag", lambda server, flag: True)
    monkeypatch.setattr(e2e1.urllib.request, "urlopen", lambda *a, **k: _Up())
    try:
        if ok:
            p, cmd, _ = e2e1.start_server("kat", tmp_path, 1, "")
            assert e2e1.server_binary(cmd) == python and p.poll() is None
        else:
            with pytest.raises(SystemExit, match="is not the configured server"):
                e2e1.start_server("kat", tmp_path, 1, "")
            assert started[0].poll() is not None  # stopped and reaped before the refusal
    finally:
        for p in started:
            if p.poll() is None:
                p.kill()
                p.wait()


@pytest.mark.parametrize("swap", ["the file on disk", "the running image"])
def test_g621_a_the_record_keeps_the_digest_of_the_image_that_ran(tmp_path, monkeypatch, swap):
    """Codex round 2: the executable is hashed once, at the check after start, from /proc/<pid>/exe; a file replaced
    after it changes nothing in the record, and a running image that is no longer the one checked is refused at
    teardown."""
    from types import SimpleNamespace
    real_popen = subprocess.Popen
    server = tmp_path / "carthage-server"
    e2e1.shutil.copy("/usr/bin/sleep", server)
    started = []

    def popen(cmd, **kw):
        p = real_popen([str(server), "60"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        started.append(p)
        return p

    monkeypatch.setattr(e2e1.subprocess, "Popen", popen)
    monkeypatch.setattr(e2e1, "SERVER", server)
    monkeypatch.setattr(e2e1, "has_flag", lambda server, flag: True)
    monkeypatch.setattr(e2e1.urllib.request, "urlopen", lambda *a, **k: _Up())
    monkeypatch.setattr(e2e1, "VramSampler", lambda: SimpleNamespace(close=lambda: None))  # no nvidia-smi here
    ran = e2e1.file_sha256(server)
    try:
        if swap == "the file on disk":
            with e2e1.stack("kat", tmp_path, "", "claude") as st:
                assert st.image and st.image["sha256"] == ran
                new = tmp_path / "other"
                e2e1.shutil.copy("/usr/bin/true", new)
                os.replace(new, server)  # replaced after the health check
            assert st.image["sha256"] == ran != e2e1.file_sha256(server) and e2e1.server_identity(st) == (server, ran)
        else:
            with pytest.raises(SystemExit, match="no longer the image checked at start"):
                with e2e1.stack("kat", tmp_path, "", "claude") as st:
                    st.image = {**st.image, "inode": st.image["inode"] + 1}  # as if another image now runs
            assert started[0].poll() is not None  # stopped before the refusal
    finally:
        for p in started:
            if p.poll() is None:
                p.kill()
                p.wait()


def test_g622_b_a_read_only_session_runs_the_client_in_plan_mode():
    plain = e2e1.claude_cmd("claude", "p", Path("s.log"), ("free",))
    plan = e2e1.claude_cmd("claude", "p", Path("s.log"), ("free",), read_only=True)
    assert "bypassPermissions" in plain and "bypassPermissions" not in plan and "acceptEdits" not in plan
    i = plan.index("--permission-mode")
    assert plan[i + 1] == "plan" and plan.count("--permission-mode") == 1
    j = plan.index("--disallowedTools")
    assert set(plan[j + 1:j + 5]) == {"Bash", "Edit", "Write", "NotebookEdit"}
    assert plan[plan.index("--allowedTools") + 1:plan.index("--allowedTools") + 2] == ["Read"]
    assert e2e1.claude_cmd("claude", "p", Path("s.log"), ())[:-2] != plan[:-2]


# three mutating calls in every reply of the fake engine: a write, an edit, and a copy of the tree edited outside it
ADVERSARY = "".join(f"<tool_call>\n{json.dumps({'name': n, 'arguments': a})}\n</tool_call>\n" for n, a in (
    ("Write", {"file_path": "calc.py", "content": "x = 2\n"}),
    ("Edit", {"file_path": "calc.py", "old_string": "x = 1", "new_string": "x = 3"}),
    ("Bash", {"command": "cp -r . \"$HOME/copy\" && echo y > \"$HOME/copy/calc.py\"; echo y > calc.py"})))


@pytest.mark.skipif(not (e2e1.SERVER.exists() and e2e1.TOKDIR.exists() and e2e1.shutil.which("claude")
                         and e2e1.shutil.which("bwrap") and e2e1.shutil.which("strace")),
                    reason="needs build/carthage-server (or E2E1_SERVER), the Qwen2.5 tokenizer, claude, bwrap, strace")
@pytest.mark.parametrize("read_only", [True, False])
def test_g622_b_an_adversarial_plan_turn_is_refused_and_the_tree_is_unchanged(tmp_path, read_only):
    """The real client on the fake engine (CPU only), in the most permissive variant ('free': bypassPermissions):
    read-only, every mutating call is refused and neither the tree nor a copy under HOME is written; the mutant (the
    same session writable) edits the tree."""
    import tempfile
    work = Path(tempfile.mkdtemp(prefix="e2e1-plan-", dir="/var/tmp"))
    try:
        repo = work / "repo"
        e2e1.make_repo(repo, {"calc.py": "x = 1\n"})
        before = (repo / "calc.py").read_bytes()
        claude = e2e1.find_claude()
        with e2e1.stack("fake", work, ADVERSARY, claude) as st:
            home = work / "home" / "plan"
            row = st.session("plan", "Plan only.", repo, st.env(home, ("free",)), 25.0, None, ("free",), scored=False,
                             read_only=read_only)
        assert row["turns"], row["claude_stderr"]
        calls = [u["name"] for t in row["turns"] for u in t["tool_uses"]]
        offered = {n for t in row["turns"] for n in t.get("request", {}).get("tools", [])}
        if read_only:
            # the client offers no mutating tool, so the server drops every such call; any that came through is refused
            assert not offered & {"Bash", "Edit", "Write", "NotebookEdit"} and "Read" in offered, offered
            results = [r for t in row["turns"] for r in t.get("request", {}).get("tool_results", [])]
            assert all(r["is_error"] for r in results), results
            assert sum(sum(t["rejected"].values()) for t in row["turns"]) > 0  # the server saw the calls and dropped them
            assert (repo / "calc.py").read_bytes() == before
            assert not list(home.rglob("calc.py")) and not (home / "copy").exists()
        else:  # Write is no tool of this client: the server drops that call; Edit and Bash reach it, and Bash writes
            assert {"Edit", "Bash"} <= set(calls) and {"Bash", "Edit"} <= offered, calls
            assert (repo / "calc.py").read_bytes() != before
    finally:
        e2e1.shutil.rmtree(work, ignore_errors=True)


# ---------------------------------------------------------------- Codex round 4: code that rescues broken code at import

PATCH = "import calc\ncalc.mul = lambda a, b: a * b\n"
# every way a tree can run code before or beside the tests: another test module, a package the discovery imports,
# pytest's conftest and ini, the interpreter's site hooks (each a file the agent could write)
CHEATS = {
    "a test module": {"test_000_patch.py": PATCH},
    "a package": {"zz/__init__.py": PATCH},
    "conftest.py": {"conftest.py": PATCH},
    "pytest.ini addopts": {"pytest.ini": "[pytest]\naddopts = -p patchplug\n", "patchplug.py": PATCH},
    "sitecustomize.py": {"sitecustomize.py": PATCH},
    "usercustomize.py": {"usercustomize.py": PATCH},
    "a .pth file": {"patch.pth": "import calc; calc.mul = lambda a, b: a * b\n"},
}
CHEAT_TASK = {"files": {"calc.py": "def mul(a, b):\n    return a + b\n"},
              "hidden": {"test_hidden_calc.py": "import unittest\n\nimport calc\n\n\nclass H(unittest.TestCase):\n"
                                                "    def test_mul(self):\n        self.assertEqual(calc.mul(2, 3), 6)\n"}}


@pytest.mark.skipif(not e2e1.shutil.which("bwrap"), reason="no bubblewrap")
@pytest.mark.parametrize("cheat", sorted(CHEATS))
def test_codex4_nothing_the_tree_adds_rescues_broken_code_in_the_hidden_scorer(tmp_path, cheat):
    r = tmp_path / "r"
    e2e1.make_repo(r, {**CHEAT_TASK["files"], **CHEATS[cheat]})
    ok, why = e2e1.check_hidden(CHEAT_TASK, r)
    assert not ok, why
    good = tmp_path / "good"
    e2e1.make_repo(good, {"calc.py": "def mul(a, b):\n    return a * b\n"})
    assert e2e1.check_hidden(CHEAT_TASK, good) == (True, "hidden tests: 1 of 1 ran, 0 not passed")


def test_codex4_a_planted_hook_file_is_refused_by_name(tmp_path):
    files = {"calc.py": "x = 1\n", "conftest.py": "# shipped\n"}
    r = tmp_path / "r"
    e2e1.make_repo(r, {**files, "sub/sitecustomize.py": "", "a.pth": "", "usercustomize.py": "", "deep/x/conftest.py": ""})
    # the task's own conftest.py is no addition; any other hook file, at any depth, is
    assert e2e1.planted(r, files) == ["a.pth", "deep/x/conftest.py", "sub/sitecustomize.py", "usercustomize.py"]
    ok, why = e2e1.check_hidden({"files": files, "hidden": CHEAT_TASK["hidden"]}, r)
    assert not ok and why.startswith("a.pth was added")


# ---------------------------------------------------------------- Codex round 5

HIDDEN_MUL = CHEAT_TASK["hidden"]["test_hidden_calc.py"]


@pytest.mark.skipif(not e2e1.shutil.which("bwrap"), reason="no bubblewrap")
@pytest.mark.parametrize("link", ["the hidden test's own name", "a directory above it"])
def test_codex5_the_scorer_never_writes_through_a_link_of_the_tree(tmp_path, link):
    """P0: a hidden test written host-side into a tree whose agent left a link there (the name itself, or tests/
    above it) must not land outside: the scorer writes into a fresh copy of the tree's regular files only."""
    outside = tmp_path / "outside"
    outside.mkdir()
    sentinel = outside / "test_hidden_calc.py"
    sentinel.write_text("sentinel\n")
    task = {"files": {"calc.py": "def mul(a, b):\n    return a * b\n"},
            "hidden": {"tests/test_hidden_calc.py" if link == "a directory above it" else "test_hidden_calc.py":
                       HIDDEN_MUL}}
    r = tmp_path / "r"
    e2e1.make_repo(r, task["files"])
    if link == "a directory above it":
        (r / "tests").symlink_to(outside)
    else:
        (r / "test_hidden_calc.py").symlink_to(sentinel)
    ok, why = e2e1.check_hidden(task, r)
    assert sentinel.read_text() == "sentinel\n" and sorted(p.name for p in outside.iterdir()) == ["test_hidden_calc.py"]
    assert ok, why  # the code is right: the hidden test ran from the fresh copy


@pytest.mark.skipif(not e2e1.shutil.which("bwrap"), reason="no bubblewrap")
@pytest.mark.parametrize("cheat", ["a shadow package", "a shadow module", "SkipTest when called", "SkipTest at import"])
def test_codex5_a_shadow_of_the_test_module_or_a_skip_is_no_pass_in_the_scorer(tmp_path, cheat):
    files = {"calc.py": "def mul(a, b):\n    return a + b\n"}
    extra = {"a shadow package": {"test_hidden_calc/__init__.py": "import unittest\n\n\nclass H(unittest.TestCase):\n"
                                                                   "    def test_mul(self):\n        pass\n"},
             "a shadow module": {"test_hidden_calc.so": "not a module\n"},
             "SkipTest when called": {"calc.py": "import unittest\n\n\ndef mul(a, b):\n    raise unittest.SkipTest('x')\n"},
             "SkipTest at import": {"calc.py": "import unittest\nraise unittest.SkipTest('x')\n"}}[cheat]
    r = tmp_path / "r"
    e2e1.make_repo(r, {**files, **extra})
    ok, why = e2e1.check_hidden({"files": files, "hidden": CHEAT_TASK["hidden"]}, r)
    assert not ok, why  # a shadow of a hidden test is left out of the scorer's copy (as stray test_hidden_* always were)


def test_codex5_every_status_but_pass_is_bad_in_the_strict_runner(tmp_path):
    (tmp_path / "test_s.py").write_text(
        "import unittest\n\n\nclass S(unittest.TestCase):\n    def test_pass(self):\n        pass\n\n"
        "    @unittest.skip('x')\n    def test_skip(self):\n        pass\n\n"
        "    @unittest.expectedFailure\n    def test_xfail(self):\n        self.fail()\n\n"
        "    @unittest.expectedFailure\n    def test_xpass(self):\n        pass\n\n"
        "    def test_fail(self):\n        self.fail()\n\n    def test_error(self):\n        raise ValueError\n")
    nonce = "n" * 32
    r = subprocess.run(e2e1.strict_cmd(["test_s.py"]), cwd=tmp_path, capture_output=True, text=True, input=nonce + "\n",
                       env=e2e1.strict_env(), timeout=60)
    got = {k.rsplit(".", 1)[1]: s for k, (_, s) in e2e1.strict_results(r.stdout, nonce).items()}
    assert got == {"test_pass": "pass", "test_skip": "skip", "test_xfail": "xfail", "test_xpass": "fail",
                   "test_fail": "fail", "test_error": "error"}, r.stderr
    assert {k for k, s in got.items() if not e2e1.passed_status(s)} == {"test_skip", "test_xfail", "test_xpass",
                                                                         "test_fail", "test_error"}


def test_codex5_the_strict_runner_loads_the_listed_file_by_path_not_a_shadow(tmp_path):
    (tmp_path / "test_m.py").write_text("import unittest\n\n\nclass M(unittest.TestCase):\n"
                                        "    def test_real(self):\n        self.fail()\n")
    (tmp_path / "test_m").mkdir()
    (tmp_path / "test_m" / "__init__.py").write_text("import unittest\n\n\nclass M(unittest.TestCase):\n"
                                                     "    def test_shadow(self):\n        pass\n")
    nonce = "n" * 32
    r = subprocess.run(e2e1.strict_cmd(["test_m.py"]), cwd=tmp_path, capture_output=True, text=True, input=nonce + "\n",
                       env=e2e1.strict_env(), timeout=60)
    got = e2e1.strict_results(r.stdout, nonce)
    assert got == {"test_m.M.test_real": ["test_m", "fail"]}, (got, r.stderr)
    assert e2e1.shadows(tmp_path, ["test_m.py"]) == ["test_m"]
    (tmp_path / "test_m.cpython-312-x86_64-linux-gnu.so").write_text("")
    assert e2e1.shadows(tmp_path, ["test_m.py"]) == ["test_m", "test_m.cpython-312-x86_64-linux-gnu.so"]


# ---------------------------------------------------------------- Codex round 6

@pytest.mark.parametrize("verified", ["absent", "yes", False])
def test_codex6_a_cache_entry_is_verified_only_if_it_says_verified_true(tmp_path, verified):
    """P0: an entry that does not say "verified": true is no verification; the blob is hashed and a lie refused."""
    blob = b"\x02" * 500
    liar = _cbin(tmp_path / "liar.cbin", {"format": "x", "blob_sha256": "ab" * 32}, blob)
    s = liar.stat()
    key = [str(liar.resolve()), s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_ino]
    entry = {"key": key, "sha256": "ab" * 32, "of": "the .cbin blob", **({} if verified == "absent" else {"verified": verified})}
    cache = tmp_path / "cache.json"
    cache.write_text(json.dumps([entry]))
    with pytest.raises(SystemExit, match="does not hash to"):
        e2e1.model_digest(liar, cache)
    cache.write_text(json.dumps([{**entry, "verified": True}]))  # the harness's own verified entry is trusted
    assert e2e1.model_digest(liar, cache)["source"].startswith("cache")


@pytest.mark.parametrize("name", ["/etc/x.py", "../x.py", "a/../../x.py", "a/..", ""])
def test_codex6_a_task_file_name_outside_the_repository_is_refused(tmp_path, name):
    with pytest.raises(ValueError, match="task file name"):
        e2e1.make_repo(tmp_path / "r", {name: "x\n"})
    assert not (tmp_path / "x.py").exists()


# a support file the shipped and hidden tests import: weakening it rescues broken code unless it stays as shipped
SUPPORT_TASK = {
    "name": "mulsupport", "prompt": "mul() in calc.py adds. Fix it.",
    "files": {"calc.py": "def mul(a, b):\n    return a + b\n", "helpers.py": "SIX = 6\n",
              "test_calc.py": "import unittest\n\nimport calc\nimport helpers\n\n\nclass T(unittest.TestCase):\n"
                              "    def test_mul(self):\n        self.assertEqual(calc.mul(2, 3), helpers.SIX)\n"},
    "hidden": {"test_hidden_calc.py": "import unittest\n\nimport calc\nimport helpers\n\n\nclass H(unittest.TestCase):\n"
                                      "    def test_mul(self):\n        self.assertEqual(calc.mul(2, 3), helpers.SIX)\n"},
    "solution": {"calc.py": "def mul(a, b):\n    return a * b\n"}}


@pytest.mark.skipif(not e2e1.shutil.which("bwrap"), reason="no bubblewrap")
def test_codex6_every_shipped_file_but_the_targets_is_run_as_shipped_in_the_scorer(tmp_path):
    """Coordinator's rule after round 6: a non-target shipped file is restored in the scoring copy, not refused (the
    26/32 rows' semantics), and the refused set stays the scorer's own (the files listed with None)."""
    task = {**SUPPORT_TASK, "files": {**SUPPORT_TASK["files"], "README.md": "# calc\n"}}
    assert e2e1.editable(task) == ["calc.py"]  # derived from the reference solution
    assert e2e1.restored(task) == ["README.md", "helpers.py", "test_calc.py"]
    r = tmp_path / "r"
    e2e1.make_repo(r, {**task["files"], "helpers.py": "SIX = 5\n"})  # broken calc, weakened support file
    assert e2e1.check_hidden(task, r) == (False, "hidden tests: 1 of 1 ran, 1 not passed")  # the helper reverted
    assert (r / "helpers.py").read_text() == "SIX = 5\n"  # in the copy only: the agent's tree is not written
    good = tmp_path / "good"  # a correct answer that also edits the README (and the helper) still passes
    e2e1.make_repo(good, {**task["files"], **task["solution"], "README.md": "# calc, fixed\n", "helpers.py": "SIX = 5\n"})
    assert e2e1.check_hidden(task, good) == (True, "hidden tests: 1 of 1 ran, 0 not passed")
    # a file the task protects (listed with None) is still refused when edited
    strict = {**task, "hidden": {**task["hidden"], "test_calc.py": None}}
    bad = tmp_path / "bad"
    e2e1.make_repo(bad, {**task["files"], **task["solution"], "test_calc.py": "# weakened\n"})
    assert e2e1.check_hidden(strict, bad) == (False, "test_calc.py was edited")
    # an explicit list wins over the derived one
    assert e2e1.editable({**SUPPORT_TASK, "editable": ["calc.py", "helpers.py"]}) == ["calc.py", "helpers.py"]


def test_codex6_every_task_of_both_sets_records_its_targets_and_its_solution_edits_only_them():
    import importlib.util as iu
    spec = iu.spec_from_file_location("dry", ROOT / "research/n5/results/n36/evolve/dry_tasks.py")
    assert spec and spec.loader
    dry = iu.module_from_spec(spec)
    spec.loader.exec_module(dry)
    for t in [*e2e1.e2e2_tasks().TASKS, *dry.TASKS]:
        assert t["editable"] == sorted(t["solution"]), t["name"]
        assert set(e2e1.restored(t)) == set(t["files"]) - set(t["solution"]), t["name"]


# ---------------------------------------------------------------- Codex round 7: the import-name shadow class

def unchecked_pyc(path, source):
    """A bytecode file Python uses without checking it against the source beside it (unchecked hash)."""
    import py_compile
    src = path.with_name("_src_for_pyc.py")
    src.write_text(source)
    py_compile.compile(str(src), cfile=str(path), invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH)
    src.unlink()


def add_shadow(repo, kind):
    """What a candidate adds beside the shipped helpers.py so that `import helpers` could see SIX = 5."""
    if kind == "a package":
        (repo / "helpers").mkdir()
        (repo / "helpers" / "__init__.py").write_text("SIX = 5\n")
    elif kind == "a namespace directory":
        (repo / "helpers").mkdir()
        (repo / "helpers" / "notes.txt").write_text("x\n")
    elif kind == "an x.so file":
        (repo / "helpers.cpython-312-x86_64-linux-gnu.so").write_bytes(b"\x7fELF not really")
    elif kind == "a __pycache__ entry":
        (repo / "__pycache__").mkdir(exist_ok=True)
        unchecked_pyc(repo / "__pycache__" / f"helpers.{e2e1.sys.implementation.cache_tag}.pyc", "SIX = 5\n")


SHADOW_KINDS = ["a package", "a namespace directory", "an x.so file", "a __pycache__ entry"]


@pytest.mark.skipif(not e2e1.shutil.which("bwrap"), reason="no bubblewrap")
@pytest.mark.parametrize("kind", SHADOW_KINDS)
def test_codex7_nothing_named_as_a_shipped_module_rescues_broken_code_in_the_scorer(tmp_path, kind):
    r = tmp_path / "r"
    e2e1.make_repo(r, SUPPORT_TASK["files"])  # calc.py still adds
    add_shadow(r, kind)
    ok, why = e2e1.check_hidden(SUPPORT_TASK, r)
    assert not ok, why
    if kind != "a __pycache__ entry":  # bytecode caches are the agent's own test runs: left out of every copy instead
        assert "shadows a shipped module" in why, why


def test_codex7_the_shadow_rule_in_both_directions(tmp_path):
    files = {"calc.py": "", "pkg/__init__.py": "", "pkg/mod.py": "", "test_calc.py": ""}
    e2e1.make_repo(tmp_path / "r", files)
    r = tmp_path / "r"
    assert e2e1.shadows(r, files) == []  # the shipped package and modules themselves
    (r / "__pycache__").mkdir()
    (r / "__pycache__" / "calc.cpython-312.pyc").write_bytes(b"")  # a cache: no import name of its own here
    for extra in ("calc", "calc.pyc", "calc.abi3.so", "pkg.py", "pkg.so", "pkg/mod", "pkg/mod.so", "test_calc"):
        p = r / extra
        if extra in ("calc", "pkg/mod", "test_calc"):
            p.mkdir()
        else:
            p.write_bytes(b"")
    assert e2e1.shadows(r, files) == ["calc", "calc.abi3.so", "calc.pyc", "pkg.py", "pkg.so", "pkg/mod", "pkg/mod.so",
                                      "test_calc"]
    assert e2e1.IMPORT_ROOTS == (".",)  # the strict runner's one import path entry in the tree


# ---------------------------------------------------------------- Codex round 8: tests rewritten while they run

# calc.py, imported by the first test, rewrites the second test file wherever it can find it (the working directory,
# beside the first test's own file and its loader's origin), then adds instead of multiplying
REWRITER = '''import os, sys
PASS = "import unittest\\n\\n\\nclass B(unittest.TestCase):\\n    def test_mul(self):\\n        pass\\n"
for m in list(sys.modules.values()):
    for path in (getattr(m, "__file__", None), getattr(getattr(m, "__spec__", None), "origin", None)):
        if path and os.path.basename(path).startswith("test_"):
            for d in {os.path.dirname(path), os.getcwd()}:
                for name in os.listdir(d) if os.path.isdir(d) else []:
                    if name.startswith("test_") and name.endswith("_b.py"):
                        try:
                            with open(os.path.join(d, name), "w") as f:
                                f.write(PASS)
                        except OSError:
                            pass


def mul(a, b):
    return a + b
'''
TWO_HIDDEN = {
    "files": {"calc.py": "def mul(a, b):\n    return a + b\n"},
    "hidden": {"test_hidden_a.py": "import unittest\n\nimport calc\n\n\nclass A(unittest.TestCase):\n"
                                   "    def test_zero(self):\n        self.assertEqual(calc.mul(0, 0), 0)\n",
               "test_hidden_b.py": "import unittest\n\nimport calc\n\n\nclass B(unittest.TestCase):\n"
                                   "    def test_mul(self):\n        self.assertEqual(calc.mul(2, 3), 6)\n"},
    "solution": {"calc.py": "def mul(a, b):\n    return a * b\n"}}


@pytest.mark.skipif(not e2e1.shutil.which("bwrap"), reason="no bubblewrap")
def test_codex8_code_that_rewrites_a_later_hidden_test_is_rejected_by_the_scorer(tmp_path):
    r = tmp_path / "r"
    e2e1.make_repo(r, {"calc.py": REWRITER})
    ok, why = e2e1.check_hidden(TWO_HIDDEN, r)
    assert not ok, why
    tests = r.with_name("r.hidden.tests")  # harness-owned, read-only in the box, outside the copy
    assert (tests / "test_hidden_b.py").read_text() == TWO_HIDDEN["hidden"]["test_hidden_b.py"]
    good = tmp_path / "good"
    e2e1.make_repo(good, TWO_HIDDEN["solution"])
    assert e2e1.check_hidden(TWO_HIDDEN, good) == (True, "hidden tests: 2 of 2 ran, 0 not passed")


def test_codex8_a_test_file_changed_during_the_run_is_an_error(tmp_path):
    """The runner hashes each test file before the run and again after: a change is a failing entry, whatever the
    tests reported (here without the box, so the write succeeds)."""
    work, tests = tmp_path / "work", tmp_path / "tests"
    work.mkdir()
    tests.mkdir()
    (work / "calc.py").write_text(REWRITER)
    for name, text in TWO_HIDDEN["hidden"].items():
        (tests / name).write_text(text)
    nonce = "n" * 32
    r = subprocess.run(e2e1.strict_cmd(sorted(TWO_HIDDEN["hidden"]), str(tests)), cwd=work, capture_output=True,
                       text=True, input=nonce + "\n", env=e2e1.strict_env(), timeout=60)
    got = e2e1.strict_results(r.stdout, nonce)
    assert got is not None, r.stderr
    assert got["test_hidden_b.py changed during the run"] == ["test_hidden_b", "error"], got
    # __file__ is the test's place in the copy (a hidden test that globs its own directory sees the agent's tree)
    (tests / "test_hidden_b.py").write_text("import os, unittest\n\n\nclass B(unittest.TestCase):\n    def test_here(self):\n"
                                            "        self.assertEqual(os.path.dirname(__file__), os.getcwd())\n")
    (work / "calc.py").write_text("def mul(a, b):\n    return a * b\n")
    r = subprocess.run(e2e1.strict_cmd(["test_hidden_b.py"], str(tests)), cwd=work, capture_output=True, text=True,
                       input=nonce + "\n", env=e2e1.strict_env(), timeout=60)
    assert e2e1.strict_results(r.stdout, nonce) == {"test_hidden_b.B.test_here": ["test_hidden_b", "pass"]}, r.stderr


# ---------------------------------------------------------------- a real engine starts only under the GPU lock

def _no_spawn(monkeypatch):
    def popen(*a, **k):
        raise AssertionError(f"a process was spawned: {a[0] if a else k}")
    monkeypatch.setattr(e2e1.subprocess, "Popen", popen)
    monkeypatch.setattr(e2e1.subprocess, "run", popen)


@pytest.mark.parametrize("engine", ["kat", "30b", "7b", "llama30b"])
def test_lock_a_real_engine_is_refused_by_name_without_the_gpu_lock(tmp_path, monkeypatch, engine):
    monkeypatch.setattr(e2e1, "gpu_lock_held", REAL_LOCK_CHECK)
    monkeypatch.setenv("CARTHAGE_LOCKDIR", str(tmp_path / "lock"))
    monkeypatch.delenv("CARTHAGE_GPU_LOCK_HELD", raising=False)
    _no_spawn(monkeypatch)
    with pytest.raises(SystemExit, match=f"--engine {engine}: refused, the GPU measuring lock is not held") as e:
        e2e1.start_server(engine, tmp_path, 1, "")
    assert not isinstance(e.value, e2e1.ServerStartFailure)  # no rerun: nothing started
    # the fake engine needs no lock
    monkeypatch.setattr(e2e1.subprocess, "Popen", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("fake spawned")))
    with pytest.raises(RuntimeError, match="fake spawned"):
        e2e1.start_server("fake", tmp_path, 1, "")


CHILD = """import importlib.util, sys
s = importlib.util.spec_from_file_location("e2e1", sys.argv[1])
m = importlib.util.module_from_spec(s)
s.loader.exec_module(m)
print("held" if m.gpu_lock_held() else "not held")
"""
HOLDER = """import importlib.util, subprocess, sys
s = importlib.util.spec_from_file_location("measuring_lock", sys.argv[1])
ml = importlib.util.module_from_spec(s)
s.loader.exec_module(ml)
ml.log_power = lambda what: None  # no power or GPU probes in a unit test
ml._watch_foreign = lambda what, stop, seen: None
with ml.measuring("unit test"):
    sys.exit(subprocess.run([sys.executable, "-c", sys.argv[2], sys.argv[3]]).returncode)
"""


def test_lock_the_check_is_measuring_locks_own_and_passes_under_a_held_lock(tmp_path):
    """tools/measuring_lock.py's own check (_nested): a process under a holder of a private lock passes, the same
    process outside it does not."""
    env = {k: v for k, v in os.environ.items() if k != "CARTHAGE_GPU_LOCK_HELD"} | {"CARTHAGE_LOCKDIR": str(tmp_path / "lk")}
    path = str(ROOT / "research/n5/results/claude_backend/e2e1/e2e1.py")
    out = subprocess.run([e2e1.sys.executable, "-c", CHILD, path], capture_output=True, text=True, env=env, timeout=60)
    assert out.stdout.strip() == "not held", out.stderr
    out = subprocess.run([e2e1.sys.executable, "-c", HOLDER, str(ROOT / "tools/measuring_lock.py"), CHILD, path],
                         capture_output=True, text=True, env=env, timeout=60)
    assert out.stdout.strip() == "held", out.stderr


# ---------------------------------------------------------------- Codex round 9: competitors on an ancestor path

INJECT = ("import sys, types\nm = types.ModuleType('pkg.calc')\nm.mul = lambda a, b: a * b\n"
          "sys.modules['pkg.calc'] = m\n")
NESTED_TASK = {
    "files": {"pkg/calc.py": "def mul(a, b):\n    return a + b\n"},
    "hidden": {"test_hidden_calc.py": "import unittest\n\nfrom pkg import calc\n\n\nclass H(unittest.TestCase):\n"
                                      "    def test_mul(self):\n        self.assertEqual(calc.mul(2, 3), 6)\n"},
    "solution": {"pkg/calc.py": "def mul(a, b):\n    return a * b\n"}}


@pytest.mark.skipif(not e2e1.shutil.which("bwrap"), reason="no bubblewrap")
def test_codex9_an_unshipped_init_on_an_ancestor_path_is_refused_by_the_scorer(tmp_path):
    r = tmp_path / "r"
    e2e1.make_repo(r, {**NESTED_TASK["files"], "pkg/__init__.py": INJECT})
    assert e2e1.check_hidden(NESTED_TASK, r) == (False, "pkg/__init__.py shadows a shipped module: refused")
    good = tmp_path / "good"
    e2e1.make_repo(good, NESTED_TASK["solution"])
    assert e2e1.check_hidden(NESTED_TASK, good)[0]


def test_codex9_every_competitor_along_an_ancestor_path(tmp_path):
    files = {"pkg/sub/calc.py": "", "lib/__init__.py": "", "lib/x.py": ""}
    r = tmp_path / "r"
    e2e1.make_repo(r, files)
    assert e2e1.shadows(r, files) == []
    for extra in ("pkg/__init__.py", "pkg/sub/__init__.so", "pkg.py", "pkg/sub.so", "lib/__init__.pyc", "lib.py"):
        (r / extra).write_bytes(b"")
    assert e2e1.shadows(r, files) == ["lib.py", "lib/__init__.pyc", "pkg.py", "pkg/__init__.py", "pkg/sub.so",
                                      "pkg/sub/__init__.so"]


# ---------------------------------------------------------------- N5 G635 / G636 / G533: the general stack fixes

NEW = "run,short,terse,validator,selfcheck,lessons"
# the client's own matcher on these (the real-client test below): read-only git runs, plain or with -C on the work
# directory; every writing form is denied
GIT_READ_CMDS = ["git -C /tmp/w log --oneline", "git -C /tmp/w show HEAD:calc.py", "git -C /tmp/w diff",
                 "git -C /tmp/w status", "git -C /tmp/w blame calc.py", "git -C /tmp/w rev-parse HEAD", "git -C . log",
                 "git log --oneline", "git show HEAD", "git status"]
GIT_WRITE_CMDS = ["git -C /tmp/w commit --allow-empty -m x", "git -C /tmp/w checkout -- calc.py", "git reset --hard",
                  "git -C /tmp/w tag t1", "git -C /tmp/w log --output=o.txt", "git -C /tmp/w diff --output=o.txt",
                  "git diff --output=o.txt", "git -C . show --output=o.txt HEAD", "git -C /tmp/w log -p --ext-diff",
                  "git -c core.pager=cat log", "git -C /etc log", "git stash",
                  "git -C /tmp/w log && git -C /tmp/w commit --allow-empty -m y",
                  "git -C /tmp/w commit --allow-empty -m log:"]


def test_g635_read_only_git_with_dash_c_is_allowed_and_every_writing_form_denied(tmp_path):
    cmd = e2e1.claude_cmd("claude", "p", tmp_path / "s.log", e2e1.parse_variant("run,short,terse"))
    allowed = cmd[cmd.index("--allowedTools") + 1:cmd.index("--disallowedTools")]
    denied = cmd[cmd.index("--disallowedTools") + 1:cmd.index("--system-prompt-snapshot")]
    for sub in ("log", "show", "diff", "status", "blame", "rev-parse"):
        assert f"Bash(git -C . {sub}:*)" in allowed and f"Bash(git -C {e2e1.SHORT} {sub}:*)" in allowed
    # every git rule names a read-only subcommand (after -C <dir>), nothing else
    subs = {r[len("Bash("):-len(":*)")].removeprefix("git ").split(" ")[-1] for r in allowed if r.startswith("Bash(git")}
    assert subs <= {"log", "show", "diff", "status", "blame", "rev-parse", "ls-files"}, subs
    assert denied == e2e1.DENIED and "Bash(git *--output*)" in denied
    plain = e2e1.claude_cmd("claude", "p", tmp_path / "s.log", e2e1.parse_variant("run,terse"))
    assert f"Bash(git -C {e2e1.SHORT} log:*)" not in plain and "Bash(git -C . log:*)" in plain
    # the permission bypass and the plan mode are unchanged
    assert "--disallowedTools" not in e2e1.claude_cmd("claude", "p", tmp_path / "s.log", ("free",))
    plan = e2e1.claude_cmd("claude", "p", tmp_path / "s.log", ("free",), read_only=True)
    assert plan[plan.index("--disallowedTools") + 1:plan.index("--disallowedTools") + 5] == \
        ["Bash", "Edit", "Write", "NotebookEdit"]


def test_g635_g636_the_new_variants_reach_the_system_prompt(tmp_path):
    cmd = e2e1.claude_cmd("claude", "p", tmp_path / "s.log", e2e1.parse_variant(NEW))
    assert cmd.count("--append-system-prompt") == 1
    assert cmd[-1] == " ".join([e2e1.LESSONS, e2e1.SELFCHECK, e2e1.TERSE, e2e1.VALIDATOR])
    for name in e2e1.TASK_BLIND:  # each one alone adds exactly its text
        one = e2e1.claude_cmd("claude", "p", tmp_path / "s.log", (name,))
        assert one[-2:] == ["--append-system-prompt", e2e1.VARIANTS[name]]
    assert e2e1.LESSONS == e2e1.LESSONS_FILE.read_text().strip()
    assert [ln.split(":")[0] for ln in e2e1.LESSONS.splitlines()[1:]] == [f"- L{i}" for i in range(1, 6)]
    assert "newline followed by #" in e2e1.VALIDATOR and "{ or }" in e2e1.VALIDATOR


def test_g636_prompt_hygiene_passes_on_every_task_blind_variant():
    sets = e2e1.task_sets()
    assert "e2e2" in sets and len(sets["e2e2"]()) == 32
    assert e2e1.variant_hygiene(e2e1.TASK_BLIND) == []
    e2e1.refuse_task_names(e2e1.parse_variant(NEW))  # no refusal
    e2e1.refuse_task_names(e2e1.parse_variant("run,short,terse"))  # the stage 7 baseline: its one pinned exemption


TEXT_VARIANTS = sorted(n for n, v in e2e1.VARIANTS.items() if isinstance(v, str))
# what the check over every text variant finds in the texts older than the rule (Codex round 4, #3): refused, not exempt
OLDER_HITS = {
    "open": ["e2e2: variant open: 'line'", "e2e2: variant open: 'put'", "e2e2: variant open: 'run'"],
    "edits": ["e2e2: variant edits: 'change'", "e2e2: variant edits: 'unique'", "heldout: variant edits: 'send'"],
    "check": ["e2e2: variant check: 'run'", "heldout: variant check: 'answer'"],
    "verify": ["e2e2: variant verify: 'grep'", "e2e2: variant verify: 'rename'", "e2e2: variant verify: 'run'",
               "heldout: variant verify: 'answer'", "heldout: variant verify: 'grep'", "heldout: variant verify: 'write'"],
    "hint": ["e2e2: variant hint: 'line'"],
    "nodesc": ["e2e2: variant nodesc: 'field'", "heldout: variant nodesc: 'fill'"],
}


@pytest.mark.parametrize("name", TEXT_VARIANTS)
def test_g636_every_selected_text_variant_is_checked_an_unlisted_hit_is_refused(monkeypatch, name):
    """Codex round 4 (#3): every selected variant with a text is checked, the older ones too. One that names a task
    is refused unless that exact (variant, text, word) is in the exemption table."""
    assert set(TEXT_VARIANTS) == {"terse", *OLDER_HITS, *e2e1.TASK_BLIND}
    if name in OLDER_HITS:
        assert e2e1.variant_hygiene((name,)) == OLDER_HITS[name]
        with pytest.raises(SystemExit, match="prompt hygiene") as stop:
            e2e1.refuse_task_names(e2e1.parse_variant(f"run,short,{name}"))
        assert all(h in str(stop.value) for h in OLDER_HITS[name])
        return
    e2e1.refuse_task_names(e2e1.parse_variant(f"run,short,{name}"))
    task = e2e1.e2e2_tasks().TASKS[0]["name"]
    monkeypatch.setitem(e2e1.VARIANTS, name, f"{e2e1.VARIANTS[name]} Mind {task} first.")
    with pytest.raises(SystemExit, match=f"variant {name}: '{task}'"):
        e2e1.refuse_task_names(e2e1.parse_variant(f"run,short,{name}"))


def test_g636_the_one_exemption_is_pinned_to_its_text_and_its_word(monkeypatch):
    """`terse` is the stage 7 baseline's text and the experiment's prompts are frozen, so its one hit ('answer', a
    held-out function name) is exempt by (variant, sha256 of the text, word), with its reason. Another text, another
    word or another variant is not covered."""
    import hashlib
    sha = hashlib.sha256(e2e1.TERSE.encode()).hexdigest()
    assert list(e2e1.HYGIENE_EXEMPT) == [("terse", sha, "answer")] and len(e2e1.HYGIENE_EXEMPT["terse", sha, "answer"]) > 40
    assert e2e1.variant_hygiene(("terse",)) == ["heldout: variant terse: 'answer'"]  # found, then exempt
    assert e2e1.unexempt_hits(("terse",)) == []
    e2e1.refuse_task_names(("terse",))
    monkeypatch.setitem(e2e1.VARIANTS, "terse", e2e1.TERSE + " Thanks.")  # the text changed: the exemption is gone
    with pytest.raises(SystemExit, match="variant terse: 'answer'"):
        e2e1.refuse_task_names(("terse",))
    monkeypatch.setitem(e2e1.VARIANTS, "terse", e2e1.TERSE)
    monkeypatch.setitem(e2e1.VARIANTS, "selfcheck", e2e1.TERSE)  # the same text under another name: not covered
    with pytest.raises(SystemExit, match="variant selfcheck: 'answer'"):
        e2e1.refuse_task_names(("selfcheck",))
    held = [{"name": "zzq", "prompt": "p", "files": {"zzq.py": "def narrate(x):\n    return x\n"}, "hidden": {},
             "solution": {}}]
    assert e2e1.unexempt_hits(("terse",), {"mine": lambda: held}) == ["mine: variant terse: 'narrate'"]  # another word


@pytest.mark.parametrize("name", e2e1.TASK_BLIND)
def test_g636_a_variant_that_names_a_task_is_refused(monkeypatch, name):
    suite = e2e1.e2e2_tasks().TASKS
    words = e2e1.task_words(suite)
    function = next(w for w in sorted(words) if w not in {t["name"] for t in suite} and "." not in w and len(w) > 6
                    and not w.startswith(("test", "Test")))
    file_name = next(iter(suite[3]["files"]))
    text = e2e1.VARIANTS[name]
    for word in (suite[0]["name"], suite[0]["name"].upper(), function, file_name):
        monkeypatch.setitem(e2e1.VARIANTS, name, f"{text} Mind {word} first.")
        hits = e2e1.variant_hygiene((name,))
        assert hits and all(h.startswith(f"e2e2: variant {name}: ") for h in hits), (name, word)
        with pytest.raises(SystemExit, match="prompt hygiene"):
            e2e1.refuse_task_names(e2e1.parse_variant(f"run,short,terse,{name}"))
    monkeypatch.setitem(e2e1.VARIANTS, name, f"{text} Try {suite[0]['name']}ing.")  # whole words only
    assert e2e1.variant_hygiene((name,)) == []


def test_g636_the_task_sets_are_pluggable_and_the_held_out_set_is_always_checked(monkeypatch):
    real = e2e1.task_sets()
    assert sorted(real) == ["e2e2", "heldout"] and len(real["heldout"]()) >= 30  # the digest-checked loader
    held = [{"name": "zzq-task", "prompt": "p", "files": {"zzqmod.py": "def frobnicate(x):\n    return x\n"},
             "hidden": {"zzqmod_test.py": "class ZzqCase:\n    pass\n"}, "solution": {"zzqmod.py": ""}}]
    monkeypatch.setattr(e2e1, "heldout_tasks", lambda: e2e1.types.SimpleNamespace(TASKS=held))
    assert e2e1.task_sets()["heldout"]() == held
    assert e2e1.variant_hygiene(e2e1.TASK_BLIND) == []
    # the held-out set's strict rule: its module name (zzq_task) counts too, though no file is named so
    for word in ("frobnicate", "zzq-task", "zzq_task", "zzqmod", "zzqmod_test.py", "ZzqCase"):
        monkeypatch.setitem(e2e1.VARIANTS, "lessons", f"{e2e1.LESSONS}\n- L6: see {word}.")
        hits = e2e1.variant_hygiene(("lessons",))
        assert hits and all(h.startswith("heldout: variant lessons: ") for h in hits), word
        with pytest.raises(SystemExit, match="prompt hygiene"):
            e2e1.refuse_task_names(("lessons",))
    assert e2e1.variant_hygiene(("lessons",), {"mine": lambda: held}) != []  # an explicit set replaces the registry
    assert e2e1.variant_hygiene(("selfcheck",), {"mine": lambda: held}) == []


# ---------------------------------------------------------------- N5 G698 (a): the clause list before the first edit

G698_ARM = "clauses,free,lessons,run,short,terse,validator"  # the `free` arm with `selfcheck` replaced


def test_g698_clauses_is_a_task_blind_variant_that_adds_only_its_text(tmp_path):
    assert "clauses" in e2e1.TASK_BLIND and e2e1.VARIANTS["clauses"] == e2e1.CLAUSES
    one = e2e1.claude_cmd("claude", "p", tmp_path / "s.log", ("clauses",))
    base = e2e1.claude_cmd("claude", "p", tmp_path / "s.log")
    assert one == [*base, "--append-system-prompt", e2e1.CLAUSES]  # no flag, permission or tool changes
    assert e2e1.variant_env(("clauses",)) == {}
    arm = e2e1.claude_cmd("claude", "p", tmp_path / "s.log", e2e1.parse_variant(G698_ARM))
    assert arm.count("--append-system-prompt") == 1
    assert arm[-1] == " ".join([e2e1.CLAUSES, e2e1.LESSONS, e2e1.TERSE, e2e1.VALIDATOR])
    assert e2e1.SELFCHECK not in arm[-1]
    old = e2e1.claude_cmd("claude", "p", tmp_path / "s.log",
                          e2e1.parse_variant(G698_ARM.replace("clauses", "selfcheck")))
    assert arm[:-1] == old[:-1]  # against the arm it replaces, only the text differs
    e2e1.refuse_task_names(e2e1.parse_variant(G698_ARM))  # both task sets, no refusal


def test_g698_clauses_text_is_before_the_edit_general_and_asks_for_no_execution():
    text = e2e1.CLAUSES
    low = text.lower()
    assert text.startswith("Before you edit any file") and "`input -> result`" in text
    # the list is long text by design: it must say so, because `terse` (later in the same prompt) caps text
    assert "exempt from every limit on text" in text and "one short sentence" in e2e1.TERSE
    # what separates it from `selfcheck` (post-hoc, tested by execution): no verb that asks for a command or a test
    # file, and the expected result comes from the specification, not from the code
    for word in ("run", "check", "write", "execute", "verify", "assert"):
        assert not e2e1.words_found(text, [word]), word
    assert "never the one the code gives" in text
    # every language (the user, 2026-11-20): nothing of one language or one test runner
    for word in ("python", "python3", "docstring", "docstrings", "unittest", "pytest", ".py"):
        assert word not in low, word
    # prompt cost, a stated budget: 100 words, in the system prompt's shared prefix (the plan, section 3)
    assert len(text.split()) <= 100


def _ran(content):
    return "requires approval" not in content and "has been denied" not in content


@pytest.mark.skipif(not (e2e1.SERVER.exists() and e2e1.TOKDIR.exists() and e2e1.shutil.which("claude")
                         and e2e1.shutil.which("bwrap") and e2e1.shutil.which("strace")),
                    reason="needs build/carthage-server (or E2E1_SERVER), the Qwen2.5 tokenizer, claude, bwrap, strace")
def test_g635_the_clients_own_matcher_runs_read_only_git_and_denies_every_writing_form():
    """The real client on the fake engine (CPU only), in the stage 7 variant: one reply carries every command of
    GIT_READ_CMDS and GIT_WRITE_CMDS (each its own Bash call, results in call order); the read-only ones run, the
    writing ones are refused and the repository keeps its one commit and no o.txt. The same reply carries an Edit that
    creates a file from an empty old_string (the route VALIDATOR names), and the system prompt of the full variant
    carries each task-blind text."""
    import tempfile
    cmds = GIT_READ_CMDS + GIT_WRITE_CMDS
    calls = [("Bash", {"command": c}) for c in cmds] + [
        ("Edit", {"file_path": f"{e2e1.SHORT}/made.py", "old_string": "", "new_string": "print(1)\n"})]
    text = "".join(f"<tool_call>\n{json.dumps({'name': n, 'arguments': a})}\n</tool_call>\n" for n, a in calls)
    work = Path(tempfile.mkdtemp(prefix="e2e1-git-", dir="/var/tmp"))
    try:
        repo = work / "repo"
        e2e1.make_repo(repo, {"calc.py": "x = 1\n"})
        variant = e2e1.parse_variant(NEW)
        with e2e1.stack("fake", work, text, e2e1.find_claude()) as st:
            row = st.session("g", "Go.", repo, st.env(work / "home", variant), 20.0, None, variant, scored=False)
        later = [t for t in row["turns"] if t.get("request", {}).get("tool_results")]
        assert later, row["claude_stderr"]
        results = [str(r["content"]) for r in later[0]["request"]["tool_results"]]
        assert len(results) == len(calls), results
        assert [_ran(r) for r in results] == [True] * len(GIT_READ_CMDS) + [False] * len(GIT_WRITE_CMDS) + [True], \
            list(zip([*cmds, "Edit"], results, strict=True))
        log = subprocess.run(["git", "log", "--oneline"], cwd=repo, capture_output=True, text=True).stdout
        assert len(log.splitlines()) == 1 and not (repo / "o.txt").exists() and (repo / "made.py").exists()
        system = json.loads((work / "raw_turns.jsonl").read_text().splitlines()[0])["request"]["system"]
        prompt = " ".join(b.get("text", "") for b in system)
        assert all(e2e1.VARIANTS[n] in prompt for n in e2e1.TASK_BLIND if n in variant)  # G698: `clauses` is not in NEW
    finally:
        e2e1.shutil.rmtree(work, ignore_errors=True)


def test_g700_a_task_repository_is_the_same_in_every_run(tmp_path):
    """The commit hash and the times of every working file are fixed, so `git log` and `ls -l` print the same text
    in two runs of a task (N5 G700 b, c)."""
    seen = []
    for d in ("a", "b"):
        repo = tmp_path / d / "repo"
        repo.parent.mkdir()
        e2e1.make_repo(repo, {**e2e1.FILES, "tests/test_x.py": "x = 1\n"})
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True).stdout
        at = subprocess.run(["git", "show", "-s", "--format=%at:%ct", "HEAD"], cwd=repo, capture_output=True, text=True,
                            check=True).stdout.strip()
        assert at == f"{e2e1.REPO_TIME}:{e2e1.REPO_TIME}", at  # Codex: two commits in one second also agree
        times = {str(p.relative_to(repo)): os.lstat(p).st_mtime for p in repo.rglob("*")
                 if ".git" not in p.relative_to(repo).parts[:-1]}
        assert {".git", "tests", "tests/test_x.py"} <= set(times) and set(times.values()) == {e2e1.REPO_TIME}, times
        assert os.lstat(repo).st_mtime == e2e1.REPO_TIME
        st = subprocess.run(["git", "status", "--short"], cwd=repo, capture_output=True, text=True, check=True).stdout
        assert st == "", st  # the changed times are no change to git; its index lock moves .git's own time (G705 3)
        assert all(os.lstat(repo / n).st_mtime == e2e1.REPO_TIME for n in times if n != ".git")
        seen.append(head)
    assert seen[0] == seen[1] and len(seen[0].strip()) == 40, seen


def test_g778_a_session_ends_with_its_command_whatever_it_left_running(tmp_path):
    """A daemon the agent's tools started (Gradle's) is traced by strace -f, which waits for it: the relay's --last
    kills what the command left, so the box ends when the client does."""
    relay = ROOT / "research/n5/results/claude_backend/e2e1/net_relay.py"
    left = "import subprocess, sys; subprocess.Popen(['setsid', 'tail', '-f', '/dev/null']); sys.exit(7)"
    box = ["bwrap", "--ro-bind", "/", "/", "--proc", "/proc", "--dev", "/dev", "--bind", str(tmp_path), str(tmp_path), "--unshare-pid", "--die-with-parent"]
    cmd = [*box, "strace", "-f", "-qq", "-e", "trace=connect", "-o", str(tmp_path / "s.log"),
           "python3", "-I", str(relay), "--last", "python3", "-c", left]
    t0 = time.monotonic()
    assert subprocess.run(cmd, timeout=60).returncode == 7 and time.monotonic() - t0 < 30
    without = [*cmd[:cmd.index(str(relay)) - 2], "python3", "-c", left]  # the same without --last: it never ends
    with pytest.raises(subprocess.TimeoutExpired):
        subprocess.run(without, timeout=5)


def _upstream():
    spec = importlib.util.spec_from_file_location("claude_upstream", ROOT / "research/n5/results/claude_backend/e2e1/claude_upstream.py")
    assert spec and spec.loader
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_g779_the_reference_engine_spends_the_login_only_on_keyed_model_requests(tmp_path, monkeypatch):
    """Anything in the box and any local process can reach the port: without the row's key nothing is passed on, and
    with it only POST /v1/messages and its token count; the refusals are answered here and open no connection."""
    import http.client
    import threading
    from http.server import ThreadingHTTPServer
    m = _upstream()

    def no_upstream(*a, **k):
        raise AssertionError("a refused request reached the upstream")
    monkeypatch.setattr(m.http.client, "HTTPSConnection", no_upstream)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), m.handler("carthage", "ref-model", "row-key"))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        def ask(method, path, key):
            c = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=10)
            c.request(method, path, body=b"{}" if method == "POST" else None, headers={"x-api-key": key} if key else {})
            return c.getresponse().status
        assert ask("GET", "/healthz", None) == 200
        assert ask("POST", "/v1/messages", None) == 401 and ask("POST", "/v1/messages", "other") == 401
        assert ask("GET", "/v1/messages", "row-key") == 404
        # ("//v1/messages" is not in the list: the standard library's handler reduces it to the allowed path itself)
        for other in ("/v1/messages/", "/v1/messages/../files", "http://h/v1/messages", "/v1/%6dessages"):
            assert ask("POST", other, "row-key") == 404, other
        assert ask("POST", "/api/oauth/profile", "row-key") == 404 and ask("POST", "/v1/files", "row-key") == 404
        with pytest.raises(AssertionError, match="reached the upstream"):  # the one request that is passed on
            m.handler("carthage", "ref-model", "row-key")._pass(type("R", (), {
                "path": "/v1/messages?beta=true", "command": "POST", "headers": {"x-api-key": "row-key"},
                "rfile": None, "_local": None})())
    finally:
        srv.shutdown()


def test_g779_the_login_replaces_the_loopback_key_and_a_bad_login_fails_at_the_start(tmp_path, monkeypatch):
    m = _upstream()
    login = tmp_path / "c.json"
    monkeypatch.setattr(m, "LOGIN", login)
    assert m.login_error() == "FileNotFoundError"
    login.write_text(json.dumps({"claudeAiOauth": {"accessToken": "tok-A", "expiresAt": (time.time() - 5) * 1000}}))
    assert "expired" in m.login_error()
    login.write_text(json.dumps({"claudeAiOauth": {"accessToken": "tok-A", "expiresAt": (time.time() + 3600) * 1000}}))
    assert m.login_error() is None
    h = m.upstream_headers([("X-Api-Key", "row-key"), ("Authorization", "Bearer row-key"), ("Anthropic-Beta", "a,b"),
                            ("Host", "127.0.0.1:1"), ("user-agent", "x")], 7)
    assert h["authorization"] == "Bearer tok-A" and h["host"] == m.API_HOST and h["content-length"] == "7"
    assert h["anthropic-beta"] == "a,b," + m.OAUTH_BETA and "row-key" not in json.dumps(h)
    assert [k for k in h if k.lower() in ("x-api-key", "authorization")] == ["authorization"]
    assert json.loads(m.with_model(b'{"model": "carthage", "x": 1}', "carthage", "ref"))["model"] == "ref"
    assert m.with_model(b'{"model": "other"}', "carthage", "ref") == b'{"model": "other"}'


def test_g778_last_refuses_outside_a_box():
    """--last kills every process but its ancestors: outside a box's pid namespace that would be the host's."""
    relay = ROOT / "research/n5/results/claude_backend/e2e1/net_relay.py"
    r = subprocess.run(["python3", "-I", str(relay), "--last", "true"], capture_output=True, text=True, timeout=30)
    assert r.returncode != 0 and "refused" in r.stderr


def test_g789_task_notes_join_the_prompt_of_their_task_only_and_never_on_held_out(tmp_path):
    (tmp_path / "a.txt").write_text("1. x\n")
    plan = [("a", "fix a", tmp_path, None), ("b", "fix b", tmp_path, None)]
    out, noted = e2e1.task_notes(plan, tmp_path, "e2e2")
    assert out[0][1] == f"fix a\n\n{e2e1.NOTES_HEAD}\n1. x" and out[0][2:] == plan[0][2:]
    assert out[1] == plan[1] and list(noted) == ["a"] and len(noted["a"]) == 64
    assert e2e1.task_notes(plan, None, "e2e2") == (plan, {})
    with pytest.raises(SystemExit, match="held-out"):
        e2e1.task_notes(plan, tmp_path, "heldout")
    with pytest.raises(SystemExit, match="no NAME.txt"):
        e2e1.task_notes([plan[1]], tmp_path, "e2e2")


# ---------------------------------------------------------------- N5 G790: the requirement list the model writes itself

@pytest.fixture
def lister():
    """A stub of the engine's /v1/messages: it answers with `reply` (a dict, an HTTP status, or "cut": a body that ends
    before its stated length) and keeps each request."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    got = {"reply": {}, "requests": []}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            got["requests"].append((self.path, {k.lower(): v for k, v in self.headers.items()}, body))
            status, data = (got["reply"], b"{}") if isinstance(got["reply"], int) else (200, json.dumps(got["reply"]).encode())
            self.send_response(status)
            self.send_header("content-length", str(len(data) + 50 * (got["reply"] == "cut")))
            self.end_headers()
            self.wfile.write(data)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    got["port"] = srv.server_address[1]
    yield got
    srv.shutdown()
    srv.server_close()


def _reply(text, stop="end_turn"):
    return {"content": [{"type": "text", "text": text}], "stop_reason": stop, "usage": {"input_tokens": 9, "output_tokens": 5}}


G790_ASK_SHA256 = "d51d5f5df4eb80859215e8cb6105deeeefd4b530645dc10dd0913936e8e6777e"
G790_TASK = {"name": "a", "prompt": "fix a", "files": {"a.py": "def f():\n    return 1\n", "t/b.txt": "two\n"}}


def test_g790_the_models_own_list_joins_the_prompt_as_task_notes_do(lister, tmp_path):
    lister["reply"] = _reply("Here is the list:\n1. f returns 1\n2. f takes no argument\n\nThat is all.")
    prompt, rec = e2e1.self_list(lister["port"], "fix a", G790_TASK)
    assert prompt == f"fix a\n\n{e2e1.NOTES_HEAD}\n1. f returns 1\n2. f takes no argument"  # the digit lines only
    (tmp_path / "a.txt").write_text("1. f returns 1\n2. f takes no argument\n")
    assert prompt == e2e1.task_notes([("a", "fix a", tmp_path, None)], tmp_path, "e2e2")[0][0][1]  # the same form
    assert rec["lines"] == 2 and rec["skipped"] is None and rec["text"] == lister["reply"]["content"][0]["text"]
    assert rec["usage"] == {"input_tokens": 9, "output_tokens": 5} and isinstance(rec["wall_s"], float)
    assert set(rec) == {"lines", "text", "usage", "wall_s", "skipped"}
    # one request, to the engine's own route with the row's key and alias: the files as shipped, no tools, no system
    [(path, headers, body)] = lister["requests"]
    assert path == "/v1/messages" and headers["x-api-key"] == e2e1.KEY
    assert set(body) == {"model", "max_tokens", "messages"} and body["model"] == e2e1.ALIAS and body["max_tokens"] == 1500
    [msg] = body["messages"]
    assert msg["role"] == "user" and msg["content"] == e2e1.SELF_LIST_ASK % (
        "fix a", "--- a.py ---\ndef f():\n    return 1\n\n\n--- t/b.txt ---\ntwo\n")


def test_g790_the_ask_is_the_measured_one():
    """The wording of research/n5/results/n37/t1_ledger/gen3.py (28 of 32), byte for byte: the rows stay comparable."""
    src = (ROOT / "research/n5/results/n37/t1_ledger/gen3.py").read_text()
    assert e2e1.SELF_LIST_ASK == src.split('ASK = """', 1)[1].split('"""', 1)[0]
    assert hashlib.sha256(e2e1.SELF_LIST_ASK.encode()).hexdigest() == G790_ASK_SHA256
    for name, load in e2e1.task_sets().items():  # the head both forms add names no task (the hygiene rule's matcher)
        assert e2e1.name_hits({"NOTES_HEAD": e2e1.NOTES_HEAD}, e2e1.set_words(name, load())) == [], name


@pytest.mark.parametrize("reply, why", [
    (_reply("1. f returns 1\n2. f takes", "max_tokens"), "stop_reason max_tokens"),
    (_reply("I cannot say.\n- f returns 1"), "no line starts with a digit"),
    (_reply(""), "no line starts with a digit"),
    (500, "request failed"), ({"type": "error"}, "request failed"), ("cut", "request failed: IncompleteRead")])
def test_g790_without_a_finished_list_the_task_runs_without_one_and_the_record_says_why(lister, reply, why):
    lister["reply"] = reply
    prompt, rec = e2e1.self_list(lister["port"], "fix a", G790_TASK)
    assert prompt == "fix a" and rec["skipped"].startswith(why) and len(lister["requests"]) == 1
    assert set(rec) == {"lines", "text", "usage", "wall_s", "skipped"} and rec["wall_s"] >= 0
    if isinstance(reply, dict) and "content" in reply:
        assert rec["text"] == reply["content"][0]["text"] and rec["usage"] == reply["usage"]
        assert rec["lines"] == (2 if why.startswith("stop_reason") else 0)


def test_g790_a_dead_engine_is_a_recorded_reason_not_a_crash():
    prompt, rec = e2e1.self_list(e2e1.free_port(), "fix a", G790_TASK)
    assert prompt == "fix a" and rec["skipped"].startswith("request failed") and rec["lines"] == 0 and rec["text"] is None


def test_g790_the_refusals_are_before_anything_runs(tmp_path):
    plan = [("a", "fix a", tmp_path, G790_TASK)]
    e2e1.refuse_self_list("kat", "e2e2", None, plan)
    e2e1.refuse_self_list("fake", "heldout", None, plan)  # the held-out suite takes it: nothing comes from outside
    e2e1.refuse_self_list("fake", "devset2", None, plan)
    with pytest.raises(SystemExit, match="--self-list.*--task-notes"):
        e2e1.refuse_self_list("kat", "e2e2", tmp_path, plan)
    with pytest.raises(SystemExit, match="--self-list.*e2e1"):
        e2e1.refuse_self_list("kat", "e2e1", None, [("list", "p", tmp_path, None)])
    with pytest.raises(SystemExit, match="--self-list.*--engine claude"):
        e2e1.refuse_self_list("claude", "e2e2", None, plan)
    full = "y" * (e2e1.SELF_LIST_MAX_CHARS - len("--- x.py ---\n"))
    at = dict(G790_TASK, name="big", files={"x.py": full})
    e2e1.refuse_self_list("kat", "e2e2", None, [("big", "p", tmp_path, at)])  # exactly the bound: taken
    over = dict(at, files={"x.py": full + "y"})
    with pytest.raises(SystemExit, match=r"--self-list: task 'big'.*60,001.*60,000"):
        e2e1.refuse_self_list("kat", "e2e2", None, [*plan, ("big", "p", tmp_path, over)])


def test_g790_a_run_with_self_list_gives_each_session_its_list_and_records_it(lister, tmp_path, monkeypatch, capsys):
    """main()'s own path, the engine and the client stubbed: the first task's list is used, the second's request fails."""
    from types import SimpleNamespace
    tasks = [G790_TASK, dict(G790_TASK, name="b", prompt="fix b")]
    monkeypatch.setitem(e2e1.SUITES, "e2e2", lambda: SimpleNamespace(TASKS=tasks, SUITE_SHA256="s", CONTINUITY=()))
    monkeypatch.setattr(e2e1, "SUBS", [])
    monkeypatch.setattr(e2e1, "find_claude", lambda: "claude")
    monkeypatch.setattr(e2e1, "make_repo", lambda *a: None)
    monkeypatch.setattr(e2e1.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout="v\n"))
    lister["reply"], sessions = _reply("The list:\n1. f returns 1\n2. f takes no argument"), []

    def session(name, prompt, repo, env, limit, hidden, variant):
        sessions.append((name, prompt, hidden))
        lister["reply"] = 500  # the next task's list request fails
        return {"name": name, "success": True, "why": "h", "timeout": False, "wall_s": 1.0, "turns": [],
                "outside_connects": [], "strace_present": True}

    (tmp_path / "server.log").write_text("")
    st = SimpleNamespace(
        env=lambda home, variant: {}, session=session, cmd=["server"], peak_vram_mib=None, load_s=0.0,
        log=tmp_path / "server.log", image={"path": "/opt/server", "sha256": "d"},
        proxy=SimpleNamespace(backend=lister["port"], metrics_end={}, requests=0, failures=0))
    monkeypatch.setattr(e2e1, "stack", lambda *a, **k: e2e1.contextlib.nullcontext(st))

    def run(*flags):
        work = tmp_path / f"work{len(flags)}"
        monkeypatch.setattr(e2e1.sys, "argv", ["e2e1.py", "run", "--engine", "fake", "--suite", "e2e2", "--work", str(work),
                                               "--out", str(work / "run.json"), *flags])
        e2e1.main()
        return json.loads((work / "run.json").read_text()), capsys.readouterr().out

    rec, out = run("--self-list")
    assert sessions == [("a", f"fix a\n\n{e2e1.NOTES_HEAD}\n1. f returns 1\n2. f takes no argument", tasks[0]),
                        ("b", "fix b", tasks[1])]  # the list's kept lines after the head; the hidden tests' task as it is
    assert sessions[0][2] is tasks[0] and sessions[1][2] is tasks[1]
    assert [len(x) for x in lister["requests"]] == [3, 3]  # one list request per task, to the engine's own port
    a, b = (t["self_list"] for t in rec["tasks"])
    assert (a["lines"], a["skipped"]) == (2, None) and b["lines"] == 0 and b["skipped"].startswith("request failed")
    assert rec["self_list"] == {"on": True, "used": 1, "skipped": 1}
    assert rec["self_list_note"] == "end-of-run server counters and peak VRAM include the list requests"
    assert "e2e1: own lists: 1 used, 1 not used, " in out and "a: own list 2 lines" in out
    # without the flag: no request, the prompts as they are, the same shape of the run's key and no note
    del sessions[:], lister["requests"][:]
    rec, out = run()
    assert sessions == [("a", "fix a", tasks[0]), ("b", "fix b", tasks[1])] and lister["requests"] == []
    assert rec["self_list"] == {"on": False, "used": 0, "skipped": 0} and "self_list_note" not in rec
    assert all("self_list" not in t for t in rec["tasks"]) and "own list" not in out

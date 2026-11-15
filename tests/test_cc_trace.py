"""tools/cc_trace.py: the scripted fake Anthropic server, the scrubbed trace and the pseudo-terminal runner. CPU only,
no claude: the fake is started in-process and takes canned requests."""
import http.client
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("cc_trace", ROOT / "tools/cc_trace.py")
assert SPEC and SPEC.loader
ct = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ct)
e2e1 = ct.harness()

TOOLS = [{"name": n, "description": "d", "input_schema": {"type": "object"}} for n in ("Bash", "Edit", "Read")]
RESULTS = ROOT / "research/n5/results/claude_backend/cc_trace"
# as tests/test_server_messages.py
PRIVATE = ("anarchy", "/home/", "claude-1000", "Dev/nvidia", "Dev-nvidia", "0b65eea4")


@pytest.fixture
def fake(tmp_path):
    made = []

    def start(*options):
        a = ct.parser().parse_args(["t", "--work", str(tmp_path), *options])
        a.files = [f"/repo/data{i:02d}.txt" for i in range(3)]
        made.append(ct.Fake(a, tmp_path))
        return made[-1]

    yield start
    for f in made:
        f.close()


def post(fake, body, path="/v1/messages?beta=true", headers=None):
    """(status, content type, body bytes) of one POST to the fake."""
    c = http.client.HTTPConnection("127.0.0.1", fake.port, timeout=30)
    c.request("POST", path, json.dumps(body), {"content-type": "application/json", "x-api-key": "k", **(headers or {})})
    r = c.getresponse()
    out = r.status, r.getheader("content-type"), r.read()
    c.close()
    return out


def events(raw):
    """The SSE stream as [(event, data)]."""
    return [(m[1], json.loads(m[2])) for m in re.finditer(r"event: (\S+)\ndata: (.*)\n\n", raw.decode())]


def request(messages, stream=True, **more):
    return {"model": "claude-opus-5-5", "max_tokens": 4096, "stream": stream, "system": "s", "tools": TOOLS,
            "messages": messages, **more}


def user(text):
    return {"role": "user", "content": [{"type": "text", "text": text}]}


def test_tool_loop_then_done(fake, tmp_path):
    """--turns Read calls over the data files, one per request, then the text; every request is recorded."""
    f = fake("--turns", "2")
    stops, blocks = [], []
    for _ in range(3):
        status, kind, raw = post(f, request([user("go")]))
        assert status == 200 and kind == "text/event-stream"
        evs = events(raw)
        assert [n for n, _ in evs] == ["message_start", "content_block_start", "content_block_delta",
                                       "content_block_stop", "message_delta", "message_stop"]
        blocks.append((evs[1][1]["content_block"], evs[2][1]["delta"]))
        stops.append(evs[4][1]["delta"]["stop_reason"])
    assert stops == ["tool_use", "tool_use", "end_turn"]
    assert [b["name"] for b, _ in blocks[:2]] == ["Read", "Read"] and blocks[0][0]["id"] == "toolu_0001"
    assert [json.loads(d["partial_json"]) for _, d in blocks[:2]] == [{"file_path": "/repo/data00.txt"},
                                                                      {"file_path": "/repo/data01.txt"}]
    assert blocks[2] == ({"type": "text", "text": ""}, {"type": "text_delta", "text": "Done."})
    assert [r["answer"] for r in f.records] == ["tool Read data00.txt", "tool Read data01.txt", "text"]
    r = f.records[0]
    assert (r["seq"], r["method"], r["path"], r["tools"], r["roles"]) == (1, "POST", "/v1/messages?beta=true",
                                                                         ["Bash", "Edit", "Read"], "u")
    assert r["headers"]["x-api-key"] == "<key>" and r["tool_keys"] == ["description", "input_schema", "name"]
    assert json.loads((tmp_path / "body_001.json").read_text()) == request([user("go")])


def test_without_the_read_tool_or_with_text_only_the_answer_is_text(fake):
    f = fake("--turns", "2")
    assert events(post(f, {**request([user("title?")]), "tools": []})[2])[4][1]["delta"]["stop_reason"] == "end_turn"
    g = fake("--turns", "2", "--text-only")
    assert events(post(g, request([user("go")]))[2])[2][1]["delta"]["text"] == "Done."
    assert f.issued == 0 and g.issued == 0


def test_summary_request_gets_a_summary(fake):
    """The client's compaction: its last message asks for a <summary> block; no tool call is spent on it."""
    f = fake("--turns", "5")
    ask = user("Write your notes in an <analysis> block, then the result in a <summary> block.")
    evs = events(post(f, request([user("go"), ask]))[2])
    text = evs[2][1]["delta"]["text"]
    assert re.fullmatch(r"<analysis>.+</analysis><summary>.+</summary>", text) and text == ct.SUMMARY_TEXT
    assert evs[4][1]["delta"]["stop_reason"] == "end_turn"
    assert f.records[0]["answer"] == "SUMMARY" and f.issued == 0


def test_limit_answers_400_with_the_estimate_and_the_limit(fake):
    f = fake("--limit", "50", "--overflow-msg", "too long: {n} > {m}")
    body = request([user("x" * 700)])
    n = ct.est_tokens(body)
    status, kind, raw = post(f, body)
    assert n > 50 and (status, kind) == (400, "application/json")
    assert json.loads(raw) == {"type": "error", "error": {"type": "invalid_request_error",
                                                          "message": f"too long: {n} > 50"}}
    assert f.records[0]["answer"] == f"400 too long: {n} > 50" and f.issued == 0
    g = fake("--limit", str(n))  # at the limit: answered
    assert post(g, body)[0] == 200


def test_default_overflow_message_is_the_one_the_client_compacts_on(fake):
    f = fake("--limit", "50")
    body = request([user("x" * 700)])
    msg = json.loads(post(f, body)[2])["error"]["message"]
    assert msg == f"prompt is too long: {ct.est_tokens(body)} tokens > 50 maximum"


def test_count_tokens_returns_the_estimate(fake):
    f = fake()
    body = {"model": "m", "messages": [user("y" * 350)]}
    status, kind, raw = post(f, body, "/v1/messages/count_tokens?beta=true")
    assert (status, kind) == (200, "application/json")
    assert json.loads(raw) == {"input_tokens": ct.est_tokens(body)} and ct.est_tokens(body) >= 100
    assert f.records[0]["answer"] == "count" and f.issued == 0


def test_estimate_is_characters_over_three_and_a_half():
    body = {"system": "abc", "tools": [], "messages": [{"role": "user", "content": "é" * 30}]}
    chars = sum(len(json.dumps(body[k], ensure_ascii=False)) for k in ("system", "tools", "messages"))
    assert ct.est_tokens(body) == int(chars / 3.5) and ct.est_tokens({}) == int(6 / 3.5)


def test_usage_scale_scales_the_reported_input_tokens(fake):
    body = request([user("z" * 400)])
    seen = []
    for scale in ("1", "0.5"):
        f = fake("--usage-scale", scale)
        seen.append(events(post(f, body)[2])[0][1]["message"]["usage"]["input_tokens"])
        assert f.records[0]["usage_in"] == seen[-1]
    assert seen == [ct.est_tokens(body), int(ct.est_tokens(body) * 0.5)]


def test_usage_out_is_the_reported_output_tokens(fake):
    f = fake("--usage-out", "2000")
    assert events(post(f, request([user("go")]))[2])[4][1]["usage"] == {"output_tokens": 2000}
    assert json.loads(post(f, request([user("go")], stream=False))[2])["usage"]["output_tokens"] == 2000
    assert events(post(fake(), request([user("go")]))[2])[4][1]["usage"] == {"output_tokens": 8}


def test_non_stream_request_gets_a_json_message(fake):
    f = fake("--turns", "1", "--usage-scale", "2")
    body = request([user("go")], stream=False)
    status, kind, raw = post(f, body)
    msg = json.loads(raw)
    assert (status, kind) == (200, "application/json")
    assert msg == {"id": "msg_0001", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
                   "content": [{"type": "tool_use", "id": "toolu_0001", "name": "Read",
                                "input": {"file_path": "/repo/data00.txt"}}],
                   "stop_reason": "tool_use", "stop_sequence": None,
                   "usage": {"input_tokens": 2 * ct.est_tokens(body), "output_tokens": 8}}
    assert json.loads(post(f, body)[2])["content"] == [{"type": "text", "text": "Done."}]


def test_other_paths_and_unparsed_bodies(fake):
    f = fake()
    assert post(f, {"a": 1}, "/v1/other")[0] == 404
    c = http.client.HTTPConnection("127.0.0.1", f.port, timeout=30)
    c.request("GET", "/v1/models")
    assert c.getresponse().status == 404
    c.close()
    assert post(f, ["not", "an", "object"])[0] == 200  # recorded as unparsed, answered with the text
    assert [(r["method"], r.get("keys")) for r in f.records] == [("POST", ["a"]), ("GET", None), ("POST", ["unparsed"])]


def test_block_types_count_nested_tool_results():
    msgs = [user("a"), {"role": "assistant", "content": [{"type": "tool_use"}]},
            {"role": "user", "content": [{"type": "tool_result", "content": [{"type": "image"}, {"type": "text"}]}]},
            {"role": "user", "content": "plain"}]
    assert ct.block_types(msgs) == {"text": 1, "tool_use": 1, "tool_result": 1, "tool_result>image": 1,
                                    "tool_result>text": 1}


def trace_of(work, home):
    uuid, digest = "b14a633a-bea3-4eb4-97eb-8a77a0f827c8", "0123456789abcdef" * 2
    last = json.dumps([{"type": "text", "text": f"CWD: {work}/repo and {home}/.cache, device {digest} " + "p" * 400}])
    return {
        "name": "t", "args": {"work": str(work), "env": ["ANTHROPIC_AUTH_TOKEN=sk-ant-api03-abcDEF", "A=1",
                                                         "CLAUDE_CODE_MAX_OUTPUT_TOKENS=1024"]},
        "env": {"ANTHROPIC_API_KEY": e2e1.KEY, "ANTHROPIC_AUTH_TOKEN": "real-token",
                "CLAUDE_CODE_MAX_OUTPUT_TOKENS": "4096"},
        "stderr": f"error in {ct.ROOT}/tools/x.py for {home.name}, Bearer abc.def-123", "claude": {"session_id": uuid},
        "requests": [{"seq": 1, "headers": {"x-claude-code-session-id": uuid, "x-claude-code-prompt-id": "p-1",
                                            "x-api-key": "<key>", "authorization": "Bearer zzz", "host": "127.0.0.1:1"},
                      "metadata": {"user_id": json.dumps({"device_id": digest, "session_id": uuid})},
                      "system_sha": "2866dbdf217d", "first_sha": "34501868968b",
                      "last": last[:300], "last_all": last[-6000:]},
                     {"seq": 2, "headers": {}, "last": ("q" * 280 + str(work))[:300], "last_all": "x"},
                     {"seq": 3, "method": "GET"}]}


def test_scrub_removes_paths_ids_and_keys(tmp_path, monkeypatch):
    home, work = tmp_path / "home/alice", tmp_path / "home/alice/scratch/w/run1"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USER", "alice")
    raw = trace_of(work, home)
    out = ct.scrub_trace(e2e1, raw, work)
    text = json.dumps(out)
    for s in (str(tmp_path), "alice", "b14a633a", "0123456789abcdef", "sk-ant", "real-token", "abc.def", "zzz", "p-1",
              "last_all"):
        assert s not in text, s
    assert out["args"] == {"work": "<work>", "env": ["ANTHROPIC_AUTH_TOKEN=<key>", "A=1",
                                                    "CLAUDE_CODE_MAX_OUTPUT_TOKENS=1024"]}
    assert out["env"] == {"ANTHROPIC_API_KEY": e2e1.KEY, "ANTHROPIC_AUTH_TOKEN": "<key>",
                          "CLAUDE_CODE_MAX_OUTPUT_TOKENS": "4096"}
    assert out["stderr"] == "error in <repo-root>/tools/x.py for <user>, <key>"
    assert out["claude"] == {"session_id": "<id>"}
    r = out["requests"][0]
    assert r["headers"] == {"x-claude-code-session-id": "<id>", "x-claude-code-prompt-id": "<id>", "x-api-key": "<key>",
                            "authorization": "<key>", "host": "127.0.0.1:1"}
    assert r["metadata"] == {"user_id": "<id>"}
    assert (r["system_sha"], r["first_sha"]) == ("2866dbdf217d", "34501868968b")  # the tool's own 12-char hashes stay
    assert r["last"].startswith('[{"type": "text", "text": "CWD: <work>/repo and <home>/.cache, device <id> ppp')
    assert r["last"].endswith("p") and len(r["last"]) < ct.LAST_KEPT
    assert out["requests"][1]["last"] == "q" * 200 and out["requests"][2] == {"seq": 3, "method": "GET"}
    assert "last_all" in raw["requests"][0]  # the raw trace is not changed
    assert ct.scrub_trace(e2e1, {"args": {"work": "w/run1"}, "requests": []}, work)["args"] == {"work": "<work>"}
    assert raw["args"]["work"] == str(work)


def test_scrub_replaces_a_path_cut_by_the_record(tmp_path, monkeypatch):
    """The record keeps 300 characters of the last message: a path cut there still becomes its placeholder."""
    home, work = tmp_path / "home/alice", tmp_path / "home/alice/scratch/w/run1"
    monkeypatch.setenv("HOME", str(home))
    subs = [(str(work), "<work>"), (str(home), "<home>")]
    assert ct.scrub_cut(e2e1, "see " + str(work)[:-9], subs, 200) == "see <work>"
    assert ct.scrub_cut(e2e1, "see " + str(home)[:8], subs, 200) == "see <work>"  # the shared start: the longest path
    assert ct.scrub_cut(e2e1, f"{work}/a " + "b" * 300, subs, 12) == "<work>/a bbb"


def test_scrub_replaces_the_dashed_project_path(tmp_path, monkeypatch):
    """Claude Code names a project directory after its path with '/' as '-'; a persisted output cites it (b_* runs)."""
    work = tmp_path / "w"
    dashed = str(work).replace("/", "-")
    trace = {"name": "t", "args": {"work": str(work)}, "requests": [
        {"seq": 1, "last": f"Full output saved to: {work}/home/.claude/projects/{dashed}-repo/x.txt"}]}
    out = json.dumps(ct.scrub_trace(ct.harness(), trace, work))
    assert dashed not in out and str(tmp_path) not in out and "<work-dashed>" in out


def test_scrub_refuses_what_it_cannot_clean(tmp_path, monkeypatch):
    home, work = tmp_path / "home/alice", tmp_path / "home/alice/scratch/w/run1"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USER", "bob")  # a name the substitutions do not know
    with pytest.raises(SystemExit, match="bob"):
        ct.scrub_trace(e2e1, {"stderr": "owned by bob", "requests": []}, work)


def test_scrub_only_writes_the_committable_copy(tmp_path, monkeypatch, capsys):
    home, work = tmp_path / "home/alice", tmp_path / "home/alice/scratch/w/run1"
    work.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USER", "alice")
    (work / "trace.json").write_text(json.dumps(trace_of(work, home)))
    monkeypatch.setattr(sys, "argv", ["cc_trace.py", "x", "--work", str(work), "--scrub-only", "--scrub-out",
                                      str(tmp_path / "out")])
    ct.main()
    assert [p.name for p in (tmp_path / "out").iterdir()] == ["run1.json"]
    out = json.loads((tmp_path / "out/run1.json").read_text())
    assert out == ct.scrub_trace(e2e1, trace_of(work, home), work) and "run1.json" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["cc_trace.py", "x", "--work", str(work), "--scrub-only"])
    with pytest.raises(SystemExit):
        ct.main()


def test_committed_traces_are_scrubbed():
    """research/n5/results/claude_backend/cc_trace: no local path, no id, no key, no long field."""
    files = sorted(RESULTS.glob("*.json"))
    assert files and (RESULTS / "README.md").is_file()
    for p in [*files, RESULTS / "README.md"]:
        text = p.read_text()
        for s in PRIVATE:
            assert s not in text, (p.name, s)
        assert not ct.ID_SHAPE.search(text) and not ct.KEY_SHAPE.search(text), p.name
    for p in files:
        d = json.loads(p.read_text())
        assert d["env"].get("ANTHROPIC_API_KEY", e2e1.KEY) == e2e1.KEY and d["args"]["work"] == "<work>", p.name
        for r in d["requests"]:
            assert "last_all" not in r and len(r.get("last", "")) <= ct.LAST_KEPT, (p.name, r["seq"])
            assert r["headers"].get("x-claude-code-session-id", "<id>") == "<id>", (p.name, r["seq"])
            assert r["headers"].get("x-api-key", "<key>") == "<key>", (p.name, r["seq"])


def test_run_pty_drives_a_command_and_logs_the_screen(tmp_path):
    code = "print('got ' + input().upper())"
    out, err, rc, timed_out = ct.run_pty([sys.executable, "-c", code], tmp_path, {"PATH": "/usr/bin:/bin"},
                                         "wait:0.5;;type:hello;;key:enter;;wait:20", 30, tmp_path / "screen.log")
    screen = (tmp_path / "screen.log").read_bytes()
    assert (out, err, rc, timed_out) == ("", "", 0, False)
    assert b"got HELLO" in screen and re.search(rb"\n@@\d+\.\d\d@@\n", screen)


def test_run_pty_answers_the_cursor_query_and_sets_the_terminal(tmp_path):
    code = ("import os, sys, tty; tty.setraw(0); sys.stdout.write('\\x1b[6n'); sys.stdout.flush(); "
            "print('reply', os.read(0, 16), os.get_terminal_size(), os.environ['TERM'])")
    _, _, rc, timed_out = ct.run_pty([sys.executable, "-c", code], tmp_path, {"PATH": "/usr/bin:/bin", "TERM": "dumb"},
                                     "wait:20", 30, tmp_path / "screen.log")
    screen = (tmp_path / "screen.log").read_bytes()
    assert (rc, timed_out) == (0, False), screen
    assert b"reply b'\\x1b[1;1R' os.terminal_size(columns=140, lines=40) xterm-256color" in screen


def test_run_pty_stops_a_client_that_outlives_its_script(tmp_path):
    _, _, rc, timed_out = ct.run_pty([sys.executable, "-c", "import time; print('up', flush=True); time.sleep(60)"],
                                     tmp_path, {"PATH": "/usr/bin:/bin"}, "wait:1", 30, tmp_path / "screen.log")
    assert timed_out and rc == -15 and b"up" in (tmp_path / "screen.log").read_bytes()


def test_run_pty_a_long_wait_ends_at_the_timeout(tmp_path):
    """Codex: a wait step longer than the run's timeout is cut at the timeout."""
    import time
    t0 = time.monotonic()
    _, _, _, timed_out = ct.run_pty([sys.executable, "-c", "import time; time.sleep(60)"], tmp_path,
                                    {"PATH": "/usr/bin:/bin"}, "wait:300", 3, tmp_path / "screen.log")
    assert timed_out and time.monotonic() - t0 < 20


def test_redact_lowercase_credential_names_and_github_tokens():
    out = ct.redact({"env": {"api_key": "x1", "Github_Token": "x2", "TOKEN": "x4"}, "args": ["--env", "api_key=x3", "TOKEN=x5"],
                     "note": "ghp_" + "a" * 36}, "dummy")
    assert out["env"] == {"api_key": "<key>", "Github_Token": "<key>", "TOKEN": "<key>"}
    assert "x3" not in json.dumps(out) and "x5" not in json.dumps(out)
    assert ct.redact({"env": {"MONKEY": "m"}}, "dummy") == {"env": {"MONKEY": "m"}}
    assert "ghp_" not in json.dumps(out)
    assert "abc.def" not in json.dumps(ct.redact({"stderr": "auth: bearer abc.def-123"}, "dummy"))


def test_scrub_cut_drops_a_credential_cut_by_the_end():
    """Codex r5: a token straddling the kept length leaves no part of itself."""
    e = ct.harness()
    for token in ("ghp_" + "b" * 36, "github_pat_" + "c" * 40, "sk-ant-api03-" + "d" * 40):
        for cut in range(len(token)):
            text = "x" * (ct.LAST_KEPT - cut) + token
            out = ct.scrub_cut(e, text, [], ct.LAST_KEPT)
            assert token[:4] not in out.replace("<key>", "") or cut >= len(token) - 3, (token, cut, out[-30:])


def test_run_pty_refuses_an_unknown_step(tmp_path):
    """Before anything is started."""
    for script in ("wait:0.2;;press:enter", "key:f13", "wait:1;;"):
        with pytest.raises(SystemExit, match="unknown script steps"):
            ct.run_pty(["/nonexistent"], tmp_path, {}, script, 30, tmp_path / "screen.log")
    assert not (tmp_path / "screen.log").exists()


def test_interactive_command_drops_what_only_p_takes(tmp_path):
    cmd = e2e1.claude_cmd("claude", "a prompt", tmp_path / "strace.log")
    got = ct.interactive(cmd)
    assert [x for x in cmd if x not in got] == ["-p", "a prompt", "--output-format", "json", "--no-session-persistence"]
    assert got[got.index("claude") + 1:][:1] == ["--bare"] and "-p" in cmd  # the harness's list is not changed


def test_seeded_home_answers_the_first_run_questions(tmp_path):
    home, repo = tmp_path / "home", tmp_path / "repo"
    (home / ".claude").mkdir(parents=True)
    ct.seed_home(home, repo, e2e1.KEY, "9.8.7", True)
    conf = json.loads((home / ".claude/.claude.json").read_text())
    assert conf == {"hasCompletedOnboarding": True, "lastOnboardingVersion": "9.8.7",
                    "customApiKeyResponses": {"approved": [e2e1.KEY[-20:]], "rejected": []},
                    "projects": {str(repo): {"hasTrustDialogAccepted": True, "hasCompletedProjectOnboarding": True}}}
    ct.seed_home(home, repo, e2e1.KEY, "9.8.7", False)
    assert "customApiKeyResponses" not in json.loads((home / ".claude/.claude.json").read_text())


def test_client_version_is_read_from_the_client(tmp_path):
    exe = tmp_path / "claude"
    exe.write_text("#!/bin/sh\necho '3.4.5 (Claude Code)'\n")
    exe.chmod(0o755)
    assert ct.client_version(str(exe), {"PATH": "/usr/bin:/bin"}) == "3.4.5"
    exe.write_text("#!/bin/sh\necho unknown\n")
    assert ct.client_version(str(exe), {"PATH": "/usr/bin:/bin"}) == ""  # unknown: the caller decides (Codex r3)
    assert ct.client_version(str(tmp_path / "missing"), {}) == ""


def test_noise_png_is_a_png_of_the_asked_side():
    data = ct.noise_png(16)
    assert data[:8] == b"\x89PNG\r\n\x1a\n" and data[16:24] == (16).to_bytes(4, "big") * 2 and data[-8:-4] == b"IEND"
    assert len(data) > 16 * 16 * 3


def test_root_is_the_checkout_not_a_fixed_path():
    assert ct.ROOT == ROOT and ct.E2E == ROOT / "research/n5/results/claude_backend/e2e1"
    assert "/home/" not in (ROOT / "tools/cc_trace.py").read_text()

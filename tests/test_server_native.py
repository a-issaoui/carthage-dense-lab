"""ROADMAP R2a: build/carthage-server (C++, no Python at serving time) against serving/app.py on the same requests:
both run tests/test_serve.py's fake engine (carthage-server --fake-engine) over the real native tokenizer and the
model's generation_config, and must agree on the status, the error's type / param / code, and the answer (choices,
text, finish reasons, usage, logprobs; for streams the text and finish reason per choice and the event framing)."""
import json
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "tools"))
BIN = Path(os.environ.get("CARTHAGE_SERVER_BIN", ROOT / "build/carthage-server"))
PDEATH = ["setpriv", "--pdeathsig", "TERM"]  # FIXES G344: a killed pytest takes its servers with it
MODEL = ROOT / "models/hf/Qwen3-0.6B"
REPLY = "Hello \U0001f600 world! STOP here."
KEY = "test-key-0123456789abcdef"
pytestmark = pytest.mark.skipif(not BIN.exists(), reason="needs build/carthage-server (make build/carthage-server)")
httpx = pytest.importorskip("httpx")


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


@pytest.fixture(scope="module")
def servers(tmp_path_factory):
    key = tmp_path_factory.mktemp("k") / "key"
    key.write_text(KEY + "\n")
    os.chmod(key, 0o600)
    port = free_port()
    p = subprocess.Popen([*PDEATH, str(BIN), "--model-dir", str(MODEL), "--fake-engine", REPLY, "--max-len", "256",
                          "--api-key-file", str(key), "--port", str(port), "--model-id", "qwen3",
                          "--rate-per-minute", "0"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    url = f"http://127.0.0.1:{port}"
    for _ in range(100):
        try:
            if httpx.get(url + "/healthz", timeout=1).status_code == 200:
                break
        except httpx.HTTPError:
            time.sleep(0.1)
    from fastapi.testclient import TestClient

    import serve as cli
    import test_serve as ts
    from runtime.native_tokenizer import NativeTokenizer
    from serving.app import ServerConfig, create_app
    tok = NativeTokenizer(str(MODEL))
    stop_ids, defaults = cli.model_settings(MODEL)
    cfg = ServerConfig(model_id="qwen3", api_key=KEY, stop_ids=stop_ids, defaults=defaults, rate_per_minute=0)
    py = TestClient(create_app(cfg, ts.FakeEngine(tok, reply=REPLY), tok))
    py.__enter__()
    yield url, py
    p.terminate()
    p.wait(10)


H = {"Authorization": f"Bearer {KEY}"}
CHAT = {"model": "qwen3", "messages": [{"role": "user", "content": "Hi"}]}
TEXT = {"model": "qwen3", "prompt": "Once upon"}


def summary(status, body):
    """What both servers must agree on (ids, timestamps and float noise excluded)."""
    if status != 200:
        e = body.get("error", {}) if isinstance(body, dict) else {}
        return {"status": status, "type": e.get("type"), "param": e.get("param"), "code": e.get("code")}
    if "data" in body:
        return {"status": 200, "models": [m["id"] for m in body["data"]]}
    if "status" in body:
        return body

    def r(v):  # the fakes' logprobs are float32 natively, double in Python: compare 4 significant digits
        return float(f"{v:.4g}")

    def lp(x):
        if x is None:
            return None
        if "content" in x:
            return [(e["token"], e["bytes"], r(e["logprob"]), [(t["token"], r(t["logprob"])) for t in e["top_logprobs"]])
                    for e in x["content"]]
        return (x["tokens"], [r(v) for v in x["token_logprobs"]],
                [{k: r(v) for k, v in d.items()} for d in x["top_logprobs"]], x["text_offset"])
    ch = [(c["index"], c.get("message", {}).get("content", c.get("text")), c["finish_reason"], lp(c.get("logprobs")))
          for c in body["choices"]]
    return {"status": 200, "object": body["object"], "choices": ch, "usage": body.get("usage")}


def stream_summary(lines):
    if not lines or lines[-1] != "data: [DONE]":
        return {"framing": "no [DONE]", "lines": lines[-3:]}
    ev = [json.loads(ln[6:]) for ln in lines[:-1]]
    if any("error" in e for e in ev):
        return {"error": [e["error"]["type"] for e in ev if "error" in e]}
    per = {}
    usage = None
    for e in ev:
        if not e["choices"]:
            usage = e["usage"]
            continue
        c = e["choices"][0]
        d = per.setdefault(c["index"], {"role": False, "text": "", "finish": None, "lp": []})
        if "delta" in c:
            d["role"] |= c["delta"].get("role") == "assistant"
            d["text"] += c["delta"].get("content", "")
            d["lp"] += [x["token"] for x in (c.get("logprobs") or {"content": []})["content"]]
        else:
            d["text"] += c["text"]
            d["lp"] += (c.get("logprobs") or {"tokens": []})["tokens"]
        d["finish"] = c["finish_reason"] or d["finish"]
    return {"choices": per, "usage": usage, "objects": sorted({e["object"] for e in ev})}


def both(servers, method, path, body=None, headers=H, stream=False):
    url, py = servers
    if stream:
        with httpx.stream(method, url + path, json=body, headers=headers, timeout=30) as r:
            nat = (r.status_code, [ln for ln in r.iter_lines() if ln])
        with py.stream(method, path, json=body, headers=headers) as r:
            pyr = (r.status_code, [ln for ln in r.iter_lines() if ln])
        if nat[0] != 200 or pyr[0] != 200:
            return (summary(nat[0], json.loads("".join(nat[1]))), summary(pyr[0], json.loads("".join(pyr[1]))))
        return stream_summary(nat[1]), stream_summary(pyr[1])
    r1 = httpx.request(method, url + path, json=body, headers=headers, timeout=30)
    r2 = py.request(method, path, json=body, headers=headers)
    return summary(r1.status_code, r1.json()), summary(r2.status_code, r2.json())


CASES = [
    ("GET", "/healthz", None), ("GET", "/v1/models", None), ("GET", "/nope", None), ("POST", "/v1/models", None),
    ("POST", "/v1/chat/completions", CHAT), ("POST", "/v1/completions", TEXT),
    ("POST", "/v1/completions", dict(TEXT, max_tokens=3)), ("POST", "/v1/chat/completions", dict(CHAT, stop=["STOP"])),
    ("POST", "/v1/chat/completions", dict(CHAT, stop="world")), ("POST", "/v1/chat/completions", dict(CHAT, stop=["STO", "world"])),
    ("POST", "/v1/chat/completions", dict(CHAT, logprobs=True, top_logprobs=2)),
    ("POST", "/v1/chat/completions", dict(CHAT, logprobs=True, stop=["STOP"])),
    ("POST", "/v1/completions", dict(TEXT, logprobs=3)), ("POST", "/v1/completions", dict(TEXT, logprobs=0, n=2)),
    ("POST", "/v1/chat/completions", dict(CHAT, n=3, temperature=0)), ("POST", "/v1/chat/completions", dict(CHAT, temperature=0)),
    ("POST", "/v1/chat/completions", dict(CHAT, top_k=5, min_p=0.1, repetition_penalty=1.2, presence_penalty=0.5,
                                          frequency_penalty=-0.5, logit_bias={"5": -100}, seed=3)),
    ("POST", "/v1/chat/completions", dict(CHAT, messages=[{"role": "system", "content": "Be brief."},
                                                          {"role": "user", "content": [{"type": "text", "text": "a"},
                                                                                       {"type": "text", "text": "b"}]}])),
    ("POST", "/v1/chat/completions", dict(CHAT, chat_template_kwargs={"enable_thinking": False})),
    ("POST", "/v1/chat/completions", dict(CHAT, max_completion_tokens=4)),
    # refusals
    ("POST", "/v1/chat/completions", dict(CHAT, model="other")), ("POST", "/v1/chat/completions", dict(CHAT, n=9)),
    ("POST", "/v1/chat/completions", dict(CHAT, tools=[{"x": 1}])), ("POST", "/v1/chat/completions", dict(CHAT, best_of=2)),
    ("POST", "/v1/chat/completions", dict(CHAT, echo=True)), ("POST", "/v1/chat/completions", dict(CHAT, response_format={"type": "x"})),
    ("POST", "/v1/chat/completions", dict(CHAT, temperature=3)), ("POST", "/v1/chat/completions", dict(CHAT, temperature=1e-9)),
    ("POST", "/v1/chat/completions", dict(CHAT, temperature="0.5")), ("POST", "/v1/chat/completions", dict(CHAT, top_p=0)),
    ("POST", "/v1/chat/completions", dict(CHAT, seed=-1)), ("POST", "/v1/chat/completions", dict(CHAT, stop=[""])),
    ("POST", "/v1/chat/completions", dict(CHAT, stop=["a"] * 9)), ("POST", "/v1/chat/completions", dict(CHAT, stop=["x" * 257])),
    ("POST", "/v1/chat/completions", dict(CHAT, stop=5)), ("POST", "/v1/chat/completions", dict(CHAT, stop=["a", 5])),
    ("POST", "/v1/chat/completions", dict(CHAT, logprobs="yes")),
    ("POST", "/v1/chat/completions", dict(CHAT, messages=[{"role": "user", "content": 5}])),
    ("POST", "/v1/chat/completions", dict(CHAT, unknown=1)),
    ("POST", "/v1/chat/completions", dict(CHAT, messages=[])), ("POST", "/v1/chat/completions", dict(CHAT, messages="x")),
    ("POST", "/v1/chat/completions", dict(CHAT, messages=[{"role": "tool", "content": "x"}])),
    ("POST", "/v1/chat/completions", dict(CHAT, messages=[{"role": "user", "content": "x", "name": "bob"}])),
    ("POST", "/v1/chat/completions", dict(CHAT, messages=[{"role": "user"}])),
    ("POST", "/v1/chat/completions", dict(CHAT, messages=[{"role": "user", "content": "x", "extra": 1}])),
    ("POST", "/v1/chat/completions", dict(CHAT, messages=[{"role": "user", "content": [{"type": "image_url"}]}])),
    ("POST", "/v1/chat/completions", dict(CHAT, logit_bias={"x": 2})), ("POST", "/v1/chat/completions", dict(CHAT, logit_bias={"1": 101})),
    ("POST", "/v1/chat/completions", dict(CHAT, logit_bias={"999999": 1})), ("POST", "/v1/chat/completions", dict(CHAT, logit_bias={"²": 1})),
    ("POST", "/v1/chat/completions", dict(CHAT, top_logprobs=2)), ("POST", "/v1/chat/completions", dict(CHAT, logprobs=3)),
    ("POST", "/v1/chat/completions", dict(CHAT, logprobs=True, top_logprobs=21)), ("POST", "/v1/chat/completions", dict(CHAT, top_k=-1)),
    ("POST", "/v1/chat/completions", dict(CHAT, repetition_penalty=0)), ("POST", "/v1/chat/completions", dict(CHAT, repetition_penalty=1e308)),
    ("POST", "/v1/chat/completions", dict(CHAT, repetition_penalty=1e-50)), ("POST", "/v1/chat/completions", dict(CHAT, repetition_penalty=100)),
    ("POST", "/v1/chat/completions", dict(CHAT, presence_penalty=3)),
    ("POST", "/v1/chat/completions", dict(CHAT, max_tokens=0)), ("POST", "/v1/chat/completions", dict(CHAT, max_tokens=10**6)),
    ("POST", "/v1/chat/completions", dict(CHAT, max_tokens=5, max_completion_tokens=6)),
    ("POST", "/v1/chat/completions", dict(CHAT, stream_options={"include_usage": True})),
    ("POST", "/v1/chat/completions", dict(CHAT, chat_template_kwargs={"add_generation_prompt": False})),
    ("POST", "/v1/completions", dict(TEXT, logprobs=6)), ("POST", "/v1/completions", dict(TEXT, logprobs=True)),
    ("POST", "/v1/completions", dict(TEXT, top_logprobs=1)), ("POST", "/v1/completions", {"model": "qwen3"}),
    ("POST", "/v1/completions", dict(TEXT, prompt="word " * 300)), ("POST", "/v1/completions", dict(TEXT, prompt=7)),
    ("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}]}),
    # X5 predicted output: accepted forms, then refusals (same wording and order as serving/app.py)
    ("POST", "/v1/chat/completions", dict(CHAT, temperature=0, prediction={"type": "content", "content": "Hello world"})),
    ("POST", "/v1/chat/completions", dict(CHAT, temperature=0, prediction={"type": "content", "content": [
        {"type": "text", "text": "Hello "}, {"type": "text", "text": "world"}]})),
    ("POST", "/v1/completions", dict(TEXT, prediction={"type": "content", "content": ""})),
    ("POST", "/v1/chat/completions", dict(CHAT, prediction="x")), ("POST", "/v1/chat/completions", dict(CHAT, prediction=[1])),
    ("POST", "/v1/chat/completions", dict(CHAT, prediction={"type": "content"})),
    ("POST", "/v1/chat/completions", dict(CHAT, prediction={"type": "text", "content": "x"})),
    ("POST", "/v1/chat/completions", dict(CHAT, prediction={"type": "content", "content": 5})),
    ("POST", "/v1/chat/completions", dict(CHAT, prediction={"type": "content", "content": "x", "extra": 1})),
    ("POST", "/v1/chat/completions", dict(CHAT, prediction={"type": "content", "content": [{"type": "image_url"}]})),
    ("POST", "/v1/chat/completions", dict(CHAT, n=2, prediction={"type": "content", "content": "x"})),
    ("POST", "/v1/chat/completions", dict(CHAT, tools=[{"x": 1}], prediction={"type": "content", "content": "x"})),
]


@pytest.mark.parametrize("case", CASES, ids=[f"{m} {p} {json.dumps(b)[:60]}" for m, p, b in CASES])
def test_same_answer(servers, case):
    method, path, body = case
    nat, py = both(servers, method, path, body)
    assert nat == py


STREAMS = [dict(CHAT, stream=True), dict(CHAT, stream=True, stream_options={"include_usage": True}),
           dict(CHAT, stream=True, stop=["STOP"]), dict(CHAT, stream=True, n=2, logprobs=True),
           dict(TEXT, stream=True, logprobs=2), dict(TEXT, stream=True, n=2, max_tokens=3)]


@pytest.mark.parametrize("body", STREAMS, ids=[json.dumps(b)[:70] for b in STREAMS])
def test_same_stream(servers, body):
    path = "/v1/chat/completions" if "messages" in body else "/v1/completions"
    nat, py = both(servers, "POST", path, body, stream=True)
    assert nat == py


def test_auth_and_body_limits(servers):
    url, py = servers
    for h in ({}, {"Authorization": "Bearer wrong"}, {"Authorization": KEY}):
        nat, pyr = both(servers, "POST", "/v1/chat/completions", CHAT, headers=h)
        assert nat == pyr and nat["status"] == 401
    big = json.dumps(dict(TEXT, prompt="x" * (1 << 20))).encode()
    r1 = httpx.post(url + "/v1/completions", content=big, headers=dict(H, **{"content-type": "application/json"}), timeout=30)
    r2 = py.post("/v1/completions", content=big, headers=dict(H, **{"content-type": "application/json"}))
    assert r1.status_code == r2.status_code == 413
    r1 = httpx.post(url + "/v1/completions", content=b"{bad", headers=dict(H, **{"content-type": "application/json"}), timeout=30)
    r2 = py.post("/v1/completions", content=b"{bad", headers=dict(H, **{"content-type": "application/json"}))
    assert r1.status_code == r2.status_code == 400

    def chunked():
        for _ in range(4):
            yield json.dumps(TEXT).encode()[:0] + b" "
        yield json.dumps(TEXT).encode()
    r1 = httpx.post(url + "/v1/completions", content=chunked(), headers=H, timeout=30)
    assert r1.status_code == 200 and r1.json()["choices"][0]["text"] == REPLY


def test_metrics_and_raw_protocol(servers):
    url, _ = servers
    httpx.get(url + "/v1/models", headers=H)
    m = httpx.get(url + "/metrics", headers=H).text
    assert 'carthage_requests_total{endpoint="/v1/models",status="200"}' in m and "carthage_generated_tokens_total" in m
    s = socket.create_connection(("127.0.0.1", int(url.rsplit(":", 1)[1])))
    s.sendall(b"GARBAGE\r\n\r\n")
    assert s.recv(4096).startswith(b"HTTP/1.1 400")
    s.close()
    s = socket.create_connection(("127.0.0.1", int(url.rsplit(":", 1)[1])))
    s.sendall(b"GET /healthz HTTP/1.1\r\n" + b"X-A: " + b"a" * 20000 + b"\r\n\r\n")
    assert s.recv(4096).startswith(b"HTTP/1.1 431")
    s.close()


def test_cli_startup_policy(tmp_path):
    def run(*args):
        return subprocess.run([str(BIN), "--model-dir", str(MODEL), "--fake-engine", "x", *args], capture_output=True,
                              text=True, timeout=30)
    assert "API key is required" in run().stderr
    assert "not a loopback address" in run("--insecure-local", "--host", "0.0.0.0").stderr
    key = tmp_path / "key"
    key.write_text("k" * 20 + "\n")
    os.chmod(key, 0o644)
    assert "readable by others" in run("--api-key-file", str(key)).stderr
    os.chmod(key, 0o600)
    key.write_text("short\n")
    assert "at least 16" in run("--api-key-file", str(key)).stderr
    assert "out of range" in run("--insecure-local", "--rate-per-minute", "-1").stderr
    assert "--reuse must be 0, 64 or 512" in run("--insecure-local", "--reuse", "100").stderr
    assert "--warm needs --reuse" in run("--insecure-local", "--reuse", "0", "--warm").stderr
    # N5 G163: a policy file excludes the lookup flags it sets and is dense-only (the fake engine and --bpts refuse it);
    # a draft comes only from a policy (no free K); --lookup with --bpts is refused instead of ignored (N5 E58)
    for args in (["--lookup", "-7"], ["--lookup-ngram", "0"], []):
        assert "--spec-policy FILE chooses" in run("--insecure-local", "--spec-policy", "" if not args else "p.json",
                                                   *args).stderr, args
    assert "--spec-policy is for the dense engine" in run("--insecure-local", "--spec-policy", "p.json").stderr
    assert "unknown option --draft" in run("--insecure-local", "--draft", "d.cbin").stderr
    assert "--lookup is for the dense engine" in run("--insecure-local", "--bpts", "--lookup", "-7").stderr


def reuse_line(*args: str) -> dict:
    """FIXES G271 / G337 / G341: the server states the effective reuse rule and warm on one stderr line at startup."""
    p = subprocess.Popen([*PDEATH, str(BIN), "--model-dir", str(MODEL), "--fake-engine", "x", "--insecure-local", "--port",
                          str(free_port()), *args], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    timer = threading.Timer(15, p.terminate)  # a server that never prints the line ends the read
    timer.start()
    try:
        assert p.stderr is not None
        for line in p.stderr:
            if line.startswith("carthage-server: reuse {"):
                return json.loads(line.split(" ", 2)[2])
        raise AssertionError("no reuse line")
    finally:
        timer.cancel()
        p.terminate()
        p.wait(10)


def test_reuse_line_states_the_effective_rule():
    # G271's default (queue 67 / 67b): reuse 64 + warm after 200 ms; --reuse 0 and --no-warm are the off switches
    assert reuse_line() == {"reuse": "align64", "warm": True, "warm_delay_ms": 200}
    assert reuse_line("--reuse", "0") == {"reuse": "off", "warm": False, "warm_delay_ms": None}
    assert reuse_line("--no-warm") == {"reuse": "align64", "warm": False, "warm_delay_ms": None}
    assert reuse_line("--reuse", "512", "--no-warm") == {"reuse": "align512", "warm": False, "warm_delay_ms": None}
    assert reuse_line("--reuse", "64", "--warm") == {"reuse": "align64", "warm": True, "warm_delay_ms": 200}
    assert reuse_line("--reuse", "64", "--warm", "--warm-delay-ms", "0")["warm_delay_ms"] == 0
    assert reuse_line("--reuse", "64", "--warm", "--no-warm")["warm"] is False  # the last flag wins
    # the last flag wins here too (G271 flip review r1 #1, declined): --warm then --no-warm leaves no warm to refuse
    assert reuse_line("--reuse", "0", "--warm", "--no-warm") == {"reuse": "off", "warm": False, "warm_delay_ms": None}


@pytest.fixture()
def slow_server(tmp_path):
    port = free_port()
    p = subprocess.Popen([*PDEATH, str(BIN), "--model-dir", str(MODEL), "--fake-engine", "word " * 100, "--fake-delay-ms", "20",
                          "--max-len", "1024", "--insecure-local", "--port", str(port), "--model-id", "qwen3",
                          "--max-queue", "0", "--rate-per-minute", "0"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    url = f"http://127.0.0.1:{port}"
    for _ in range(100):
        try:
            if httpx.get(url + "/healthz", timeout=1).status_code == 200:
                break
        except httpx.HTTPError:
            time.sleep(0.1)
    yield url
    p.terminate()
    p.wait(10)


def generated(url):
    m = httpx.get(url + "/metrics").text
    return float(next(ln.split()[-1] for ln in m.splitlines() if ln.startswith("carthage_generated_tokens_total ")))


def test_admission_is_atomic_and_decided_before_the_200(slow_server):
    import threading
    codes = []

    def go():
        with httpx.stream("POST", slow_server + "/v1/chat/completions", json=dict(CHAT, stream=True, max_tokens=30),
                          timeout=60) as r:
            body = "".join(r.iter_lines())
            codes.append((r.status_code, "rate_limit_error" in body))
    th = [threading.Thread(target=go) for _ in range(4)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    assert codes.count((200, False)) >= 1 and (429, True) in codes and (200, True) not in codes, codes


def test_a_disconnect_stops_generation(slow_server):
    before = generated(slow_server)
    s = socket.create_connection(("127.0.0.1", int(slow_server.rsplit(":", 1)[1])))
    body = json.dumps(dict(CHAT, stream=True, max_tokens=100)).encode()
    s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: " +
              str(len(body)).encode() + b"\r\n\r\n" + body)
    s.recv(4096)  # the first events
    s.close()
    time.sleep(1.5)  # 100 tokens would take 2 s
    produced = generated(slow_server) - before
    assert produced < 40, produced
    assert httpx.get(slow_server + "/healthz").status_code == 200  # and the slot is free again
    r = httpx.post(slow_server + "/v1/completions", json=dict(TEXT, max_tokens=2), timeout=30)
    assert r.status_code == 200


def _raw(url, data, read=4096):
    s = socket.create_connection(("127.0.0.1", int(url.rsplit(":", 1)[1])))
    s.sendall(data)
    out = s.recv(read)
    s.close()
    return out


def test_round1_parser_and_validation(servers, tmp_path):
    url, py = servers
    auth = f"Authorization: Bearer {KEY}\r\n".encode()
    body = json.dumps(TEXT).encode()
    # chunk data must end in CRLF; the request line must be exactly METHOD SP target SP HTTP/1.x
    assert _raw(url, b"POST /v1/completions HTTP/1.1\r\n" + auth + b"Transfer-Encoding: chunked\r\n\r\n1\r\nAxx0\r\n\r\n").startswith(b"HTTP/1.1 400")
    assert _raw(url, b"GET /healthz HTTP/1.9\r\n\r\n").startswith(b"HTTP/1.1 400")
    assert _raw(url, b"GET /healthz HTTP/1.1 JUNK\r\n\r\n").startswith(b"HTTP/1.1 400")
    # one-byte chunks with extensions: the body is assembled (framing is dropped as it goes)
    chunks = b"".join(b"1;ext=" + b"x" * 50 + b"\r\n" + bytes([c]) + b"\r\n" for c in body) + b"0\r\n\r\n"
    out = _raw(url, b"POST /v1/completions HTTP/1.1\r\n" + auth + b"Transfer-Encoding: chunked\r\n\r\n" + chunks, 65536)
    assert out.startswith(b"HTTP/1.1 200") and REPLY.encode() in out
    for raw in (b'{"model": "qwen3", "prompt": "a\\q"}', b'{"model": "qwen3", "prompt": "a", "temperature": NaN}',
                b'{"model": "qwen3", "prompt": "a\x01"}'):
        r1 = httpx.post(url + "/v1/completions", content=raw, headers=dict(H, **{"content-type": "application/json"}))
        r2 = py.post("/v1/completions", content=raw, headers=dict(H, **{"content-type": "application/json"}))
        assert r1.status_code == r2.status_code == 400, (raw, r1.text, r2.text)
    for body in ({"messages": [{"role": "user", "content": "x"}], "unknown": 1},
                 dict(CHAT, messages=[{"role": "user", "content": [5]}]),
                 dict(CHAT, messages=[{"role": "user", "content": [{"type": "text", "text": 5}]}]),
                 dict(CHAT, messages=[{"role": "user", "content": "x", "extra": 1, "name": "b"}])):
        nat, pyr = both(servers, "POST", "/v1/chat/completions", body)
        assert nat == pyr, body


def test_round1_key_file_symlink_and_clean_shutdown(tmp_path):
    real = tmp_path / "real"
    real.write_text("k" * 20 + "\n")
    os.chmod(real, 0o600)
    link = tmp_path / "link"
    link.symlink_to(real)
    r = subprocess.run([str(BIN), "--model-dir", str(MODEL), "--fake-engine", "x", "--api-key-file", str(link)],
                       capture_output=True, text=True, timeout=30)
    assert r.returncode != 0 and "cannot open" in r.stderr
    port = free_port()
    p = subprocess.Popen([*PDEATH, str(BIN), "--model-dir", str(MODEL), "--fake-engine", "x", "--insecure-local", "--port", str(port)],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    for _ in range(100):
        try:
            if httpx.get(f"http://127.0.0.1:{port}/healthz", timeout=1).status_code == 200:
                break
        except httpx.HTTPError:
            time.sleep(0.1)
    p.terminate()
    assert p.wait(10) == 0


def test_round2_regressions(servers):
    url, py = servers
    auth = f"Authorization: Bearer {KEY}\r\n".encode()
    body = json.dumps(TEXT).encode()
    head = b"POST /v1/completions HTTP/1.1\r\n" + auth + b"Transfer-Encoding: chunked\r\n\r\n"
    one = hex(len(body))[2:].encode() + b"\r\n" + body + b"\r\n"
    s = socket.create_connection(("127.0.0.1", int(url.rsplit(":", 1)[1])))
    s.settimeout(1.0)
    s.sendall(head + one + b"0\r\n")  # the final blank line is missing: no response yet
    try:
        early = s.recv(100)
    except socket.timeout:
        early = b""
    s.close()
    assert early == b""
    assert _raw(url, head + one + b"0\r\nX-Trailer: 1\r\n\r\n", 65536).startswith(b"HTTP/1.1 200")
    assert _raw(url, head + b"1;" + b"e" * 5000 + b"\r\nA\r\n0\r\n\r\n").startswith(b"HTTP/1.1 400")
    raw = b'{"model": "qwen3", "prompt": "a\xff"}'
    r1 = httpx.post(url + "/v1/completions", content=raw, headers=dict(H, **{"content-type": "application/json"}))
    r2 = py.post("/v1/completions", content=raw, headers=dict(H, **{"content-type": "application/json"}))
    assert r1.status_code == r2.status_code == 400
    nat, pyr = both(servers, "POST", "/v1/chat/completions", dict(CHAT, top_k=2**31, temperature=0.5))
    assert nat == pyr and nat["status"] == 200
    before = float(next(ln.split()[-1] for ln in httpx.get(url + "/metrics", headers=H).text.splitlines()
                        if ln.startswith("carthage_prompt_tokens_total ")))
    r = httpx.post(url + "/v1/completions", json=dict(TEXT, n=3), headers=H).json()
    after = float(next(ln.split()[-1] for ln in httpx.get(url + "/metrics", headers=H).text.splitlines()
                       if ln.startswith("carthage_prompt_tokens_total ")))
    assert after - before == r["usage"]["prompt_tokens"]

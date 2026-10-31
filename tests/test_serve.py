"""ROADMAP P1: serving/app.py with a fake engine (no GPU) and the native tokenizer: auth, validation and refusals,
chat / text completions with and without streaming, stop strings across chunks, UTF-8 split across tokens, length
limits, the bounded queue (429), rate limits, body limits, metrics, and the CLI's startup policy."""
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime import native_dense  # noqa: E402

pytestmark = pytest.mark.skipif(not native_dense.available(), reason="needs build/libcarthage_dense.so (tokenizer)")
fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from serving.app import Guard  # noqa: E402

MODEL = ROOT / "models/hf/Qwen3-0.6B"
KEY = "test-key-0123456789abcdef"
EOS = [151645, 151643]


class FakeEngine:
    """Streams a fixed reply's ids (then EOS); records every call. delay: seconds per token (queue tests)."""

    def __init__(self, tok, reply="Hello \U0001f600 world! STOP here.", vocab=151936, max_len=256, delay=0.0):
        self.reply_ids = tok.encode(reply, add_special_tokens=False)
        self.vocab, self.max_len, self.delay = vocab, max_len, delay
        self.calls = []

    def stream_ex(self, ids, max_new, stop_ids=(), temperature=0.0, top_p=1.0, top_k=0, min_p=0.0,
                  repetition_penalty=1.0, presence_penalty=0.0, frequency_penalty=0.0, logit_bias=None, seed=0,
                  top_logprobs=-1, on_token=lambda t, lp, top: True):
        """P2 path: the same reply; logprob of token t is -t / 1e6, its alternatives t+1, t+2, ..."""
        self.calls.append(dict(path="ex", ids=list(ids), max_new=max_new, seed=seed, top_logprobs=top_logprobs,
                               temperature=temperature, top_p=top_p, top_k=top_k, min_p=min_p,
                               repetition_penalty=repetition_penalty, presence_penalty=presence_penalty,
                               frequency_penalty=frequency_penalty, logit_bias=logit_bias))
        return self._run(max_new, stop_ids, lambda t: on_token(t, -t / 1e6, [(t + i, -(t + i) / 1e6)
                                                                            for i in range(max(0, top_logprobs))]))

    def stream(self, ids, max_new, stop_ids=(), temperature=0.0, top_p=1.0, seed=0, on_token=lambda t: True,
               prediction=None):
        self.calls.append({"path": "plain", "ids": list(ids), "max_new": max_new, "stop_ids": list(stop_ids),
                           "temperature": temperature, "top_p": top_p, "seed": seed, "prediction": prediction})
        return self._run(max_new, stop_ids, on_token)

    def _run(self, max_new, stop_ids, on_token):
        n = 0
        self.produced = 0
        for t in self.reply_ids + [EOS[0]]:
            if t in stop_ids:
                return n, {"finish": "stop"}
            if n >= max_new:
                return n, {"finish": "length"}
            time.sleep(self.delay)
            n += 1
            self.produced = n
            if not on_token(t):
                return n, {"finish": "callback"}
        return n, {"finish": "length"}


@pytest.fixture(scope="module")
def tok():
    from runtime.native_tokenizer import NativeTokenizer
    return NativeTokenizer(str(MODEL))


def make(tok, **kw):
    from serving.app import ServerConfig, create_app
    eng = kw.pop("engine", None) or FakeEngine(tok)
    raise_exc = kw.pop("raise_server_exceptions", True)
    cfg = ServerConfig(model_id="qwen3", api_key=kw.pop("api_key", KEY), stop_ids=EOS,
                       defaults={"temperature": 0.6, "top_p": 0.95}, **kw)
    c = TestClient(create_app(cfg, eng, tok), raise_server_exceptions=raise_exc)
    c.__enter__()  # one event loop for every request, as uvicorn runs the server (the engine lock lives on it)
    return c, eng


H = {"Authorization": f"Bearer {KEY}"}
CHAT = {"model": "qwen3", "messages": [{"role": "user", "content": "Hi"}]}


def test_auth_is_required_and_constant_time_compared(tok):
    c, _ = make(tok)
    assert c.get("/healthz").json() == {"status": "ok"}  # health needs no key and says nothing else
    for h in ({}, {"Authorization": "Bearer wrong"}, {"Authorization": KEY}):
        r = c.post("/v1/chat/completions", json=CHAT, headers=h)
        assert r.status_code == 401 and r.json()["error"]["type"] == "authentication_error"
    assert c.get("/v1/models", headers={}).status_code == 401
    assert c.get("/v1/models", headers=H).json()["data"][0]["id"] == "qwen3"


def test_chat_completion_renders_the_template_and_returns_openai_shape(tok):
    c, eng = make(tok)
    r = c.post("/v1/chat/completions", json=CHAT, headers=H)
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["object"] == "chat.completion" and j["choices"][0]["message"] == {"role": "assistant",
                                                                               "content": "Hello \U0001f600 world! STOP here."}
    assert j["choices"][0]["finish_reason"] == "stop"
    assert eng.calls[0]["ids"] == tok.chat_ids(CHAT["messages"])
    assert eng.calls[0]["stop_ids"] == EOS and eng.calls[0]["temperature"] == 0.6 and eng.calls[0]["top_p"] == 0.95
    u = j["usage"]
    assert u["prompt_tokens"] == len(eng.calls[0]["ids"]) and u["completion_tokens"] == len(eng.reply_ids)


def test_prediction_reaches_greedy_requests_only_and_is_validated(tok):
    # X5 predicted output: exact drafts for the plain greedy path; the reply itself never depends on it
    c, eng = make(tok)
    text = "def f(x):\n    return x + 1\n"
    for content in (text, [{"type": "text", "text": text[:9]}, {"type": "text", "text": text[9:]}]):
        r = c.post("/v1/chat/completions", json=dict(CHAT, temperature=0, prediction={"type": "content", "content": content}),
                   headers=H)
        assert r.status_code == 200, r.text
        assert r.json()["choices"][0]["message"]["content"] == "Hello \U0001f600 world! STOP here."
        assert eng.calls[-1]["prediction"] == tok.encode(text, add_special_tokens=False)
    r = c.post("/v1/completions", json={"model": "qwen3", "prompt": "x", "temperature": 0,
                                        "prediction": {"type": "content", "content": text}}, headers=H)
    assert r.status_code == 200 and eng.calls[-1]["prediction"] == tok.encode(text, add_special_tokens=False)
    r = c.post("/v1/chat/completions", json=dict(CHAT, temperature=0.7, prediction={"type": "content", "content": text}),
               headers=H)
    assert r.status_code == 200 and eng.calls[-1]["prediction"] is None  # sampled: no speculation, nothing passed
    assert c.post("/v1/chat/completions", json=dict(CHAT, temperature=0), headers=H).status_code == 200
    assert eng.calls[-1]["prediction"] is None
    for bad in ({"type": "content"}, {"type": "text", "content": "x"}, {"type": "content", "content": 5},
                {"type": "content", "content": [{"type": "image_url", "image_url": "u"}]},
                {"type": "content", "content": "x", "extra": 1}):
        r = c.post("/v1/chat/completions", json=dict(CHAT, prediction=bad), headers=H)
        assert r.status_code == 400 and r.json()["error"]["param"] == "prediction", (bad, r.text)
    r = c.post("/v1/chat/completions", json=dict(CHAT, n=2, prediction={"type": "content", "content": "x"}), headers=H)
    assert r.status_code == 400 and r.json()["error"]["param"] == "prediction"


def test_stop_strings_cut_across_chunks_and_set_finish(tok):
    c, _ = make(tok)
    r = c.post("/v1/chat/completions", json=dict(CHAT, stop=["STO", "world"]), headers=H).json()
    assert r["choices"][0]["message"]["content"] == "Hello \U0001f600 " and r["choices"][0]["finish_reason"] == "stop"


def test_streaming_events_join_to_the_reply_and_keep_utf8_whole(tok):
    c, eng = make(tok)
    with c.stream("POST", "/v1/chat/completions", json=dict(CHAT, stream=True, stream_options={"include_usage": True}),
                  headers=H) as r:
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
        lines = [ln for ln in r.iter_lines() if ln]
    assert lines[-1] == "data: [DONE]"
    events = [json.loads(ln[6:]) for ln in lines[:-1]]
    assert events[0]["choices"][0]["delta"] == {"role": "assistant", "content": ""}
    text = "".join(e["choices"][0]["delta"].get("content", "") for e in events if e["choices"])
    assert text == "Hello \U0001f600 world! STOP here."
    for e in events:  # no chunk ever holds half a character
        for ch in e["choices"]:
            assert "�" not in ch["delta"].get("content", "")
    assert events[-2]["choices"][0]["finish_reason"] == "stop"
    assert events[-1]["choices"] == [] and events[-1]["usage"]["completion_tokens"] == len(eng.reply_ids)


def test_text_completion_and_length_finish(tok):
    c, eng = make(tok)
    r = c.post("/v1/completions", json={"model": "qwen3", "prompt": "Once upon", "max_tokens": 3}, headers=H).json()
    assert r["object"] == "text_completion" and r["choices"][0]["finish_reason"] == "length"
    assert eng.calls[0]["ids"] == tok.encode("Once upon") and eng.calls[0]["max_new"] == 3
    assert r["usage"]["completion_tokens"] == 3


def test_refusals_are_openai_shaped_400s(tok):
    c, _ = make(tok)
    for body, param in ((dict(CHAT, n=9), "n"), (dict(CHAT, tools=[{"x": 1}]), "tools"),
                        (dict(CHAT, logit_bias={"x": 2}), "logit_bias"), (dict(CHAT, logit_bias={"1": 101}), "logit_bias"),
                        (dict(CHAT, logit_bias={"999999": 1}), "logit_bias"), (dict(CHAT, presence_penalty=3), "presence_penalty"),
                        (dict(CHAT, top_logprobs=2), "top_logprobs"), (dict(CHAT, logprobs=3), "logprobs"),
                        (dict(CHAT, logprobs=True, top_logprobs=21), "top_logprobs"), (dict(CHAT, top_k=-1), "top_k"),
                        (dict(CHAT, repetition_penalty=0), "repetition_penalty"), (dict(CHAT, repetition_penalty=1e308), "repetition_penalty"),
                        (dict(CHAT, repetition_penalty=1e-50), "repetition_penalty"), (dict(CHAT, best_of=2), "best_of"),
                        (dict(CHAT, response_format={"type": "json_object"}), "response_format"),
                        (dict(CHAT, temperature=3), "temperature"), (dict(CHAT, temperature=1e-9), "temperature"),
                        (dict(CHAT, stop=[""]), "stop"), (dict(CHAT, stop=["a"] * 9), "stop"),
                        (dict(CHAT, unknown_option=1), "unknown_option"), (dict(CHAT, messages=[]), "messages"),
                        (dict(CHAT, messages=[{"role": "tool", "content": "x"}]), "messages.0.role"),
                        (dict(CHAT, max_tokens=10**6), "max_tokens"), (dict(CHAT, stream_options={"include_usage": True}),
                                                                      "stream_options")):
        r = c.post("/v1/chat/completions", json=body, headers=H)
        assert r.status_code == 400, (param, r.text)
        e = r.json()["error"]
        assert e["type"] == "invalid_request_error" and (e["param"] or "").startswith(param.split(".")[0]), (param, e)
    r = c.post("/v1/chat/completions", json=dict(CHAT, model="other"), headers=H)
    assert r.status_code == 404 and r.json()["error"]["code"] == "model_not_found"
    r = c.post("/v1/chat/completions", content=b"{not json", headers=dict(H, **{"content-type": "application/json"}))
    assert r.status_code == 400


def test_long_prompt_and_body_limits(tok):
    c, _ = make(tok, max_body_bytes=4096)
    r = c.post("/v1/completions", json={"model": "qwen3", "prompt": "word " * 2000}, headers=H)
    assert r.status_code == 413
    c, _ = make(tok)
    r = c.post("/v1/completions", json={"model": "qwen3", "prompt": "word " * 300}, headers=H)  # > the fake's 256
    assert r.status_code == 400 and r.json()["error"]["code"] == "context_length_exceeded"


def test_queue_full_is_429_with_retry_after(tok):
    eng = FakeEngine(tok, delay=0.05)
    c, _ = make(tok, engine=eng, max_queue=1, rate_per_minute=0)
    results = []

    def go():
        results.append(c.post("/v1/chat/completions", json=CHAT, headers=H).status_code)
    th = [threading.Thread(target=go) for _ in range(4)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    assert sorted(results).count(200) >= 2 and 429 in results, results


def test_rate_limit_per_client_and_trusted_proxy(tok):
    c, _ = make(tok, rate_per_minute=2)
    codes = [c.get("/v1/models", headers=H).status_code for _ in range(3)]
    assert codes == [200, 200, 429]
    c, _ = make(tok, rate_per_minute=2)  # an untrusted peer cannot dodge the limit with X-Forwarded-For
    codes = [c.get("/v1/models", headers=dict(H, **{"x-forwarded-for": f"10.0.0.{i}"})).status_code for i in range(3)]
    assert codes == [200, 200, 429]
    c, _ = make(tok, rate_per_minute=2, trusted_proxies=("testclient",))
    codes = [c.get("/v1/models", headers=dict(H, **{"x-forwarded-for": f"10.0.0.{i}"})).status_code for i in range(3)]
    assert codes == [200, 200, 200]


def test_metrics_count_requests_and_tokens(tok):
    c, eng = make(tok)
    c.post("/v1/chat/completions", json=CHAT, headers=H)
    m = c.get("/metrics", headers=H).text
    assert 'carthage_requests_total{endpoint="/v1/chat/completions",status="200"} 1.0' in m
    assert f"carthage_generated_tokens_total {float(len(eng.reply_ids))}" in m


def test_cli_startup_policy(tmp_path):
    def run(*args):
        return subprocess.run([sys.executable, str(ROOT / "tools/serve.py"), "--model-dir", str(MODEL), "--cbin", "x",
                               *args], capture_output=True, text=True, timeout=60)
    assert "API key is required" in run().stderr
    assert "not a loopback address" in run("--insecure-local", "--host", "0.0.0.0").stderr
    key = tmp_path / "key"
    key.write_text("k" * 20 + "\n")
    os.chmod(key, 0o644)
    assert "readable by others" in run("--api-key-file", str(key)).stderr
    os.chmod(key, 0o600)
    key.write_text("short\n")
    assert "at least 16" in run("--api-key-file", str(key)).stderr


def test_streamed_deltas_join_to_the_tokenizers_decode(tok):
    """IncrementalDetokenizer on arbitrary ids (UTF-8 cut anywhere, special ids skipped) == decode(skip_special)."""
    import random
    from serving.textstream import IncrementalDetokenizer
    rnd = random.Random(0)
    for _ in range(400):
        ids = [rnd.randrange(tok.vocab_size) for _ in range(rnd.randint(1, 30))]
        d = IncrementalDetokenizer(tok.token_bytes, tok.is_special)
        out = "".join(d.add(i) for i in ids) + d.flush()
        assert out == tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False), ids


# ---- Codex round 1 regressions (reports/redteam/2026-10-28.md)

def test_unknown_paths_do_not_grow_metrics_and_are_openai_404s(tok):
    c, _ = make(tok)
    for i in range(5):
        r = c.get(f"/random-{i}", headers=H)
        assert r.status_code == 404 and "error" in r.json()
    assert c.post("/v1/models", headers=H).status_code == 405
    m = c.get("/metrics", headers=H).text
    assert "random-" not in m and 'endpoint="other",status="404"} 5.0' in m


def test_loopback_check_resolves_names():
    sys.path.insert(0, str(ROOT / "tools"))
    import serve as cli
    assert cli.is_loopback("127.0.0.1") and cli.is_loopback("::1") and not cli.is_loopback("0.0.0.0")
    fake = lambda addrs: (lambda h, p: [(0, 0, 0, "", (a, 0)) for a in addrs])  # noqa: E731
    assert cli.is_loopback("localhost", fake(["127.0.0.1", "::1"]))
    assert not cli.is_loopback("localhost", fake(["127.0.0.1", "192.168.1.5"]))
    assert not cli.is_loopback("localhost", fake([]))


def test_chunked_oversized_body_is_an_openai_413(tok):
    c, _ = make(tok, max_body_bytes=1000)

    def gen():
        for _ in range(10):
            yield b"x" * 200
    r = c.post("/v1/completions", content=gen(), headers=dict(H, **{"content-type": "application/json"}))
    assert r.status_code == 413 and r.json()["error"]["message"].startswith("request body over")


def _asgi_call(app, body, disconnect_after_body):
    """Drives the ASGI app directly: the body, then (optionally at once) the client's disconnect."""
    import asyncio
    sent = []

    async def run():
        msgs = [{"type": "http.request", "body": json.dumps(body).encode(), "more_body": False}]
        gate = asyncio.Event()

        async def receive():
            if msgs:
                return msgs.pop(0)
            if not disconnect_after_body:
                await gate.wait()
            return {"type": "http.disconnect"}

        async def send(m):
            sent.append(m)
        scope = {"type": "http", "method": "POST", "path": "/v1/chat/completions", "headers":
                 [(b"authorization", f"Bearer {KEY}".encode()), (b"content-type", b"application/json")],
                 "query_string": b"", "client": ("127.0.0.1", 1), "server": ("t", 80), "scheme": "http",
                 "http_version": "1.1", "root_path": ""}
        await app(scope, receive, send)
    asyncio.run(run())
    return sent


def test_a_disconnect_stops_generation_at_the_next_token(tok):
    from serving.app import ServerConfig, create_app
    eng = FakeEngine(tok, reply="word " * 200, max_len=1024, delay=0.002)
    app = create_app(ServerConfig(model_id="qwen3", api_key=KEY, stop_ids=EOS), eng, tok)
    _asgi_call(app, dict(CHAT, max_tokens=400), disconnect_after_body=True)
    produced = len(eng.calls) and eng.calls[0]
    assert produced and eng.produced < 20, eng.produced  # 200 available: stopped almost at once


def test_streaming_admission_is_decided_before_the_200(tok):
    eng = FakeEngine(tok, delay=0.05)
    c, _ = make(tok, engine=eng, max_queue=0, rate_per_minute=0)
    codes = []

    def go():
        with c.stream("POST", "/v1/chat/completions", json=dict(CHAT, stream=True), headers=H) as r:
            body = "".join(r.iter_lines())
            codes.append((r.status_code, "rate_limit_error" in body))
    th = [threading.Thread(target=go) for _ in range(3)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    assert (200, False) in codes and (429, True) in codes and (200, True) not in codes, codes  # never 200 + in-band 429


def test_max_queue_zero_still_serves_one_request(tok):
    c, _ = make(tok, max_queue=0)
    assert c.post("/v1/chat/completions", json=CHAT, headers=H).status_code == 200


def test_a_client_that_stops_reading_stops_its_generation(tok):
    import asyncio
    from serving.app import Server, ServerConfig
    eng = FakeEngine(tok, reply="word " * 200, max_len=1024)
    srv = Server(ServerConfig(model_id="qwen3", api_key=KEY, stop_ids=EOS), eng, tok)
    params = {"ids": [1, 2, 3], "max_new": 300, "seed": 0, "stops": [], "n": 1, "top_logprobs": -1,
              "sampling": {"temperature": 0.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0, "repetition_penalty": 1.0,
                           "presence_penalty": 0.0, "frequency_penalty": 0.0, "logit_bias": {}}}
    taken = []
    r = asyncio.run(srv.run(params, lambda t, entries: (taken.append(t), len(taken) < 3)[1], lambda: False))
    assert r.overflow and r.completion_tokens < 10


def test_rate_limiter_state_is_hard_bounded(tok):
    c, _ = make(tok, rate_clients=3, trusted_proxies=("testclient",))
    for i in range(20):
        c.get("/v1/models", headers=dict(H, **{"x-forwarded-for": f"10.0.1.{i}"}))
    guard = c.app
    assert isinstance(guard, Guard) and len(guard.srv.rates) <= 3


def test_internal_errors_say_nothing_more(tok):
    class Broken(FakeEngine):
        def stream(self, *a, **k):
            raise RuntimeError("secret path /home/x")
    c, _ = make(tok, engine=Broken(tok), raise_server_exceptions=False)
    r = c.post("/v1/chat/completions", json=CHAT, headers=H)
    assert r.status_code == 500 and r.json()["error"]["message"] == "internal server error" and "secret" not in r.text


def test_unsupported_message_fields_and_long_stops_are_refused(tok):
    c, _ = make(tok)
    for body in (dict(CHAT, messages=[{"role": "developer", "content": "x"}]),
                 dict(CHAT, messages=[{"role": "user", "content": "x", "name": "bob"}]),
                 dict(CHAT, stop=["x" * 257])):
        assert c.post("/v1/chat/completions", json=body, headers=H).status_code == 400


def test_round2_cancel_holds_the_slot_until_the_engine_stops(tok):
    import asyncio
    from serving.app import Server, ServerConfig
    eng = FakeEngine(tok, reply="word " * 200, max_len=1024, delay=0.01)
    srv = Server(ServerConfig(model_id="qwen3", api_key=KEY, stop_ids=EOS), eng, tok)
    params = {"ids": [1, 2, 3], "max_new": 300, "seed": 0, "stops": [], "n": 1, "top_logprobs": -1,
              "sampling": {"temperature": 0.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0, "repetition_penalty": 1.0,
                           "presence_penalty": 0.0, "frequency_penalty": 0.0, "logit_bias": {}}}

    async def go():
        t = asyncio.ensure_future(srv.run(params, None, lambda: False))
        await asyncio.sleep(0.05)
        t.cancel()
        try:
            await t
        except asyncio.CancelledError:
            pass
        # cancellation returned only after the engine stopped: the slot is free and the engine did stop early
        return srv.slot.locked(), eng.produced
    locked, produced = asyncio.run(go())
    assert not locked and produced < 50


def test_round2_cli_limits_and_health_rate_limit(tok):
    r = subprocess.run([sys.executable, str(ROOT / "tools/serve.py"), "--model-dir", str(MODEL), "--cbin", "x",
                        "--insecure-local", "--rate-per-minute", "-1"], capture_output=True, text=True, timeout=60)
    assert "must not be negative" in r.stderr
    sys.path.insert(0, str(ROOT / "tools"))
    import serve as cli
    fake = lambda addrs: (lambda h, p: [(0, 0, 0, "", (a, 0)) for a in addrs])  # noqa: E731
    assert cli.loopback_address("localhost", fake(["::1", "127.0.0.1"])) == "127.0.0.1"
    c, _ = make(tok, rate_per_minute=2)
    assert [c.get("/healthz").status_code for _ in range(3)] == [200, 200, 429]



# ---- P2: sampling options, model defaults, logprobs, n

def test_p2_defaults_and_paths(tok):
    c, eng = make(tok)  # defaults temperature 0.6 / top_p 0.95 only: the certified path
    c.post("/v1/chat/completions", json=CHAT, headers=H)
    assert eng.calls[-1]["path"] == "plain"
    from serving.app import ServerConfig, create_app
    eng2 = FakeEngine(tok)
    cfg = ServerConfig(model_id="qwen3", api_key=KEY, stop_ids=EOS,
                       defaults={"temperature": 0.6, "top_p": 0.95, "top_k": 20, "repetition_penalty": 1.05})
    c2 = TestClient(create_app(cfg, eng2, tok))
    c2.__enter__()
    c2.post("/v1/chat/completions", json=CHAT, headers=H)  # generation_config's top_k / penalty apply
    call = eng2.calls[-1]
    assert call["path"] == "ex" and call["top_k"] == 20 and call["repetition_penalty"] == 1.05 and call["temperature"] == 0.6
    c2.post("/v1/chat/completions", json=dict(CHAT, top_k=0, repetition_penalty=1.0), headers=H)  # the request wins
    assert eng2.calls[-1]["path"] == "plain"
    c2.post("/v1/chat/completions", json=dict(CHAT, temperature=0, repetition_penalty=1.0), headers=H)  # greedy: top_k moot
    assert eng2.calls[-1]["path"] == "plain"
    c2.post("/v1/chat/completions", json=dict(CHAT, logit_bias={"5": -100}, min_p=0.1, presence_penalty=0.5,
                                              frequency_penalty=0.2), headers=H)
    call = eng2.calls[-1]
    assert call["logit_bias"] == {5: -100.0} and call["min_p"] == 0.1 and call["presence_penalty"] == 0.5


def test_p2_chat_logprobs(tok):
    c, eng = make(tok)
    r = c.post("/v1/chat/completions", json=dict(CHAT, logprobs=True, top_logprobs=2), headers=H).json()
    lp = r["choices"][0]["logprobs"]["content"]
    assert len(lp) == len(eng.reply_ids) and all(len(e["top_logprobs"]) == 2 for e in lp)
    t0 = eng.reply_ids[0]
    assert lp[0]["logprob"] == -t0 / 1e6 and lp[0]["bytes"] == list(tok.token_bytes(t0))
    assert b"".join(bytes(e["bytes"]) for e in lp).decode() == r["choices"][0]["message"]["content"]
    r = c.post("/v1/chat/completions", json=CHAT, headers=H).json()
    assert r["choices"][0]["logprobs"] is None


def test_p2_text_logprobs_and_n(tok):
    c, eng = make(tok)
    r = c.post("/v1/completions", json={"model": "qwen3", "prompt": "Once", "logprobs": 3, "n": 3, "seed": 7},
               headers=H).json()
    assert [ch["index"] for ch in r["choices"]] == [0, 1, 2]
    assert [cl["seed"] for cl in eng.calls[-3:]] == [7, 8, 9]
    lp = r["choices"][0]["logprobs"]
    assert len(lp["tokens"]) == len(lp["token_logprobs"]) == len(lp["top_logprobs"]) == len(eng.reply_ids)
    assert all(len(t) <= 3 for t in lp["top_logprobs"]) and lp["text_offset"][0] == 0
    assert r["usage"]["completion_tokens"] == 3 * len(eng.reply_ids)


def test_p2_streaming_n_and_logprobs(tok):
    c, eng = make(tok)
    with c.stream("POST", "/v1/chat/completions", json=dict(CHAT, stream=True, n=2, logprobs=True), headers=H) as r:
        events = [json.loads(ln[6:]) for ln in r.iter_lines() if ln.startswith("data: {")]
    for i in (0, 1):
        mine = [e["choices"][0] for e in events if e["choices"] and e["choices"][0]["index"] == i]
        assert mine[0]["delta"] == {"role": "assistant", "content": ""} and mine[-1]["finish_reason"] == "stop"
        text = "".join(ch["delta"].get("content", "") for ch in mine)
        toks = [e["token"] for ch in mine for e in (ch.get("logprobs") or {"content": []})["content"]]
        assert text == "Hello \U0001f600 world! STOP here." and len(toks) == len(eng.reply_ids)


def test_p2_round1_regressions(tok):
    c, eng = make(tok)
    r = c.post("/v1/chat/completions", json=dict(CHAT, stop=["STOP"], logprobs=True), headers=H).json()
    content = r["choices"][0]["message"]["content"]
    got = b"".join(bytes(e["bytes"]) for e in r["choices"][0]["logprobs"]["content"])
    # a token is reported only when its whole text is in the answer: no logprob for the stop string's tokens (" STOP"
    # carries the space the answer keeps, so the reported tokens are a prefix of the answer)
    assert content == "Hello \U0001f600 world! " and content.startswith(got.decode()) and "STOP" not in got.decode()
    with c.stream("POST", "/v1/chat/completions", json=dict(CHAT, stream=True, stop=["STOP"], logprobs=True),
                  headers=H) as s:
        ev = [json.loads(ln[6:]) for ln in s.iter_lines() if ln.startswith("data: {")]
    streamed = b"".join(bytes(e["bytes"]) for x in ev for ch in x["choices"]
                        for e in (ch.get("logprobs") or {"content": []})["content"])
    assert streamed.decode() == got.decode()  # the same entries, streamed
    c.post("/v1/chat/completions", json=dict(CHAT, repetition_penalty=2.5), headers=H)
    assert eng.calls[-1]["repetition_penalty"] == 2.5
    r = c.post("/v1/chat/completions", json=dict(CHAT, logit_bias={"²": 1}), headers=H)
    assert r.status_code == 400 and r.json()["error"]["param"] == "logit_bias"
    c.post("/v1/completions", json={"model": "qwen3", "prompt": "x", "n": 2, "seed": 2**63 - 1, "temperature": 0.5,
                                    "top_k": 3}, headers=H)
    assert [cl["seed"] for cl in eng.calls[-2:]] == [2**63 - 1, 2**63]


def test_p7_oversized_headers_are_refused(tok):
    c, _ = make(tok)
    r = c.get("/healthz", headers={"x-big": "a" * 20000})
    assert r.status_code == 431 and r.json()["error"]["message"] == "request headers too large"
    many = {f"x-h{i}": "1" for i in range(120)}
    assert c.get("/healthz", headers=many).status_code == 431


def test_p7_raw_request_head_is_bounded_before_parsing():
    import socket
    import threading
    import time

    import uvicorn

    from serving.http_head import MAX_HEAD, BoundedHeadH11

    async def app(scope, receive, send):
        if scope["type"] != "http":
            return
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-length", b"2")]})
        await send({"type": "http.response.body", "body": b"ok"})

    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, http=BoundedHeadH11, log_level="error",
                                           h11_max_incomplete_event_size=MAX_HEAD))
    th = threading.Thread(target=server.run, daemon=True)
    th.start()
    try:
        while not server.started:
            time.sleep(0.05)

        def status(head: bytes, pieces: int = 1) -> int:
            with socket.create_connection(("127.0.0.1", port), timeout=10) as c:
                step = -(-len(head) // pieces)
                try:
                    for i in range(0, len(head), step):
                        c.sendall(head[i:i + step])
                        time.sleep(0.01)
                except OSError:  # the server answered and closed mid-head
                    pass
                return int(c.recv(4096).split()[1])
        base = b"GET / HTTP/1.1\r\nHost: x\r\n"
        assert status(base + b"X-A: " + b"a" * 8000 + b"\r\n\r\n") == 200
        assert status(base + b"X-Ows:" + b" " * 20000 + b"a\r\n\r\n") == 431  # one read, whitespace a parser strips
        assert status(base + b"X-Big: " + b"a" * 40000 + b"\r\n\r\n", pieces=8) == 431  # spread over reads
        assert status(base + b"X-Big: " + b"a" * 40000 + b"\r\n", pieces=8) == 431  # never finished
    finally:
        server.should_exit = True
        th.join(10)


def test_p7_union_error_locations_do_not_depend_on_what_was_imported_first():
    # typing caches Union objects by equality (member order ignored); another module's Union[List[str], str] used to
    # flip the Python server's stop error location to stop.list[str] (the differential suite caught it in a full run)
    code = '''
import fastapi, fastapi.responses, prometheus_client, pydantic, starlette.exceptions  # the app's imports, then the
import serving.textstream  # other spelling last, so typing's bounded cache still holds it when the models are built
from typing import Dict, List, Optional, Union
_ = (Optional[Union[List[str], str]], Optional[Union[int, bool]], Union[List[int], str], Dict[str, Union[str, float, int, bool]])
from pydantic import ValidationError
from serving.app import ChatRequest
for v in (5, ["a", 5]):
    try:
        ChatRequest(model="m", messages=[{"role": "user", "content": "x"}], stop=v)
    except ValidationError as e:
        print(".".join(map(str, e.errors()[0]["loc"])))
'''
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT, timeout=120)
    assert r.stdout.split() == ["stop.str", "stop.str"], r.stdout + r.stderr

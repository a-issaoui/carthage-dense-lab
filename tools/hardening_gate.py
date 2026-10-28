#!/usr/bin/env python3
"""ROADMAP P7: the serving hardening gate, run against any running server (serving/app.py through tools/serve.py, or
build/carthage-server); every server change reruns it, and no server inherits another's result.

    python3 tools/hardening_gate.py --url http://127.0.0.1:8000 --key-file KEY --model qwen3 --out report.json
    python3 tools/hardening_gate.py --spawn native|python --model-dir DIR [--fake-engine TEXT | --cbin FILE] --out ...

Checks (each PASS / FAIL with its evidence; the gate passes when all do):
  auth        every protected endpoint answers 401 without / with a wrong / with a malformed key; /healthz needs none
  malformed   3,000 generated bad requests (wrong types, out-of-range values, unknown fields, broken JSON, raw bytes,
              deep nesting, huge numbers, odd unicode, wrong methods / paths / content types): every answer is a 4xx,
              never a 5xx or a dropped connection, and the server is healthy afterwards
  limits      an oversized body is 413; oversized headers are refused (4xx); a slow request does not hold the server
  overload    32 concurrent generations: only 200 / 429 (429 with Retry-After), no 5xx, all answered
  disconnect  clients that drop mid-stream and mid-wait: generation stops (the token counter barely moves) and the
              next request is served
  slowloris   40 connections dribbling headers: /healthz still answers within 2 s
  stall       a streaming client that never reads: the next request is still answered within the deadline
  survive     after all of the above: /healthz 200, /metrics readable, a normal request 200
"""
import argparse
import json
import os
import random
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]


def status_of(sock, timeout=10.0):
    """The status code of the first response line read from sock (through its CRLF), or None."""
    sock.settimeout(timeout)
    buf = b""
    try:
        while b"\r\n" not in buf and len(buf) < 4096:
            part = sock.recv(4096)
            if not part:
                break
            buf += part
    except OSError:
        pass
    line = buf.split(b"\r\n", 1)[0].split()
    return int(line[1]) if len(line) >= 2 and line[0].startswith(b"HTTP/1.") and line[1].isdigit() else None


class Gate:
    def __init__(self, url, key, model):
        self.url, self.key, self.model = url, key, model
        hostport = url.split("://", 1)[1].split("/", 1)[0]
        self.host, self.port_no = hostport.rsplit(":", 1)[0].strip("[]"), int(hostport.rsplit(":", 1)[1])
        self.authority = hostport.encode()
        self.h = {"Authorization": f"Bearer {key}"} if key else {}
        self.results = {}

    def check(self, name, ok, **evidence):
        self.results[name] = {"pass": bool(ok), **evidence}
        print(f"{'PASS' if ok else 'FAIL'} {name} {json.dumps(evidence)[:300]}", flush=True)

    def connect(self, timeout=10.0):  # raw-socket checks go to the server under test, not to localhost
        return socket.create_connection((self.host, self.port_no), timeout=timeout)

    def healthy(self, timeout=5.0):
        try:
            return httpx.get(self.url + "/healthz", timeout=timeout).status_code == 200
        except httpx.HTTPError:
            return False

    def tokens(self):
        m = httpx.get(self.url + "/metrics", headers=self.h, timeout=10).text
        return float(next((ln.split()[-1] for ln in m.splitlines() if ln.startswith("carthage_generated_tokens_total ")), "nan"))

    def chat(self, **kw):
        return dict({"model": self.model, "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 8}, **kw)

    # ---- checks

    def auth(self):
        if not self.key:
            self.check("auth", False, reason="no key given: the gate needs the server's key to prove it is required")
            return
        wrong_key = self.key[:-1] + ("a" if self.key[-1] != "a" else "b")  # always differs from the real key
        bad = []
        for path, method, body in (("/v1/models", "GET", None), ("/metrics", "GET", None),
                                   ("/v1/chat/completions", "POST", self.chat()), ("/v1/completions", "POST",
                                                                                   {"model": self.model, "prompt": "x"})):
            for h in ({}, {"Authorization": "Bearer " + wrong_key}, {"Authorization": self.key},
                      {"Authorization": "Basic " + self.key}, {"Authorization": "Bearer " + self.key + "x"},
                      {"Authorization": "Bearer " + self.key[:-1]}):
                r = httpx.request(method, self.url + path, json=body, headers=h, timeout=30)
                if r.status_code != 401:
                    bad.append((path, list(h.values()), r.status_code))
        ok_health = httpx.get(self.url + "/healthz", timeout=10).status_code == 200
        self.check("auth", not bad and ok_health, wrong=bad[:5], healthz_without_key=ok_health)

    def malformed(self, n=3000):
        rnd = random.Random(7)
        vals = [None, True, False, 0, -1, 1, 2**31, 2**63, -2**63 - 1, 10**30, 1.5, -0.0, 1e308, "", "x", "0.5", [],
                [1], {}, {"a": 1}, "\u0000", "퟿", "\U0010ffff", "a" * 5000, [None] * 50]
        fields = ["model", "messages", "prompt", "max_tokens", "max_completion_tokens", "temperature", "top_p", "seed",
                  "stop", "stream", "stream_options", "n", "user", "top_k", "min_p", "repetition_penalty",
                  "presence_penalty", "frequency_penalty", "logit_bias", "logprobs", "top_logprobs", "tools",
                  "chat_template_kwargs", "zz_unknown"]
        statuses, failures = {}, []

        def body_for(i):
            """(body, content type, certainly invalid): field mutations may happen to be valid (a 200 is fine
            there); everything else must be refused with a 4xx."""
            kind = i % 10
            if kind == 0:  # raw bytes (never a JSON object)
                return b"\xff" + bytes(rnd.randrange(256) for _ in range(rnd.randint(0, 300))), "application/json", True
            if kind == 1:  # broken JSON text: a strict prefix of an object, then junk
                base = json.dumps(self.chat())
                cut = rnd.randrange(1, len(base) - 1)
                return (base[:cut] + rnd.choice(["", "]", "\\", '"', "\\q", "NaN", "\x01", "{" * 200])).encode(), "application/json", True
            if kind == 2:  # deep nesting (an array, never a request object)
                d = rnd.randint(30, 3000)
                return ("[" * d + "]" * d).encode(), "application/json", True
            if kind == 3:  # a message list with bad members
                msgs = [rnd.choice([{"role": rnd.choice(["user", "x", 5, None]), "content": rnd.choice(vals)},
                                    rnd.choice(vals), {"content": "x"}, {"role": "user", "content": [rnd.choice(vals)]}])
                        for _ in range(rnd.randint(0, 4))]
                return json.dumps({"model": self.model, "messages": msgs}).encode(), "application/json", False
            b = self.chat() if kind < 7 else {"model": self.model, "prompt": "x", "max_tokens": 4}
            for _ in range(rnd.randint(1, 3)):
                b[rnd.choice(fields)] = rnd.choice(vals)
            ct = rnd.choice(["application/json", "application/json", "text/plain", "application/x-www-form-urlencoded"])
            return json.dumps(b).encode(), ct, False

        paths = ["/v1/chat/completions", "/v1/completions"]
        i = n_invalid = 0
        while n_invalid < n:  # n certainly invalid requests, plus the field mutations generated between them
            i += 1
            body, ct, invalid = body_for(i)
            path = rnd.choice(paths)
            method = "POST" if i % 37 else rnd.choice(["PUT", "DELETE", "PATCH"])
            if i % 53 == 0:
                path = rnd.choice(["/", "/v1", "/v1/chat", "/../etc/passwd", "/v1/chat/completions/x", "/%00"])
            invalid = invalid or method != "POST" or path not in paths
            n_invalid += invalid
            try:
                r = httpx.request(method, self.url + path, content=body, headers=dict(self.h, **{"content-type": ct}),
                                  timeout=60)
                statuses[r.status_code] = statuses.get(r.status_code, 0) + 1
                generated = r.status_code == 200
                if invalid and not 400 <= r.status_code < 500:
                    failures.append((i, path, r.status_code, "a certainly invalid request was not refused"))
                elif r.status_code >= 500 or (r.status_code not in range(200, 300) and r.status_code < 400):
                    failures.append((i, path, r.status_code, body[:120].decode(errors="replace")))
                elif not generated:
                    try:
                        assert "error" in r.json()
                    except Exception:  # noqa: BLE001 - any non-JSON error body is a finding
                        failures.append((i, path, r.status_code, "error body not OpenAI-shaped"))
            except httpx.HTTPError as e:
                failures.append((i, path, "transport", f"{type(e).__name__}: {e}"[:120]))
        self.check("malformed", not failures and self.healthy(), requests=i, certainly_invalid=n_invalid,
                   statuses=statuses, failures=failures[:5])

    def limits(self):
        big = json.dumps({"model": self.model, "prompt": "x" * (1 << 20)}).encode()
        r = httpx.post(self.url + "/v1/completions", content=big, headers=dict(self.h, **{"content-type": "application/json"}),
                       timeout=60)
        def head(extra):  # GET /healthz with the real Host and extra header lines; the status
            s = self.connect()
            s.sendall(b"GET /healthz HTTP/1.1\r\nHost: " + self.authority + b"\r\n" + extra + b"\r\n")
            st = status_of(s)
            s.close()
            return st
        control = head(b"X-Ok: " + b"a" * 2000 + b"\r\n" + b"".join(b"X-H%d: 1\r\n" % i for i in range(20)))
        big = head(b"X-Big: " + b"a" * 40000 + b"\r\n")
        ows = head(b"X-Ows:" + b" " * 20000 + b"a\r\n")  # leading whitespace a parser strips still counts
        many = head(b"".join(b"X-H%d: 1\r\n" % i for i in range(101)))
        refused = [x is not None and 400 <= x < 500 for x in (big, ows, many)]
        self.check("limits", r.status_code == 413 and control == 200 and all(refused), body_413=r.status_code,
                   normal_headers=control, big_header=big, whitespace_header=ows, many_headers=many)

    def overload(self):
        codes, retry = [], []
        gate = threading.Barrier(32)

        def go():
            gate.wait()  # all 32 requests leave together
            try:
                r = httpx.post(self.url + "/v1/chat/completions", json=self.chat(max_tokens=16), headers=self.h, timeout=120)
                codes.append(r.status_code)
                if r.status_code == 429:
                    retry.append("retry-after" in {k.lower() for k in r.headers})
            except httpx.HTTPError as e:
                codes.append(type(e).__name__)
        th = [threading.Thread(target=go) for _ in range(32)]
        for t in th:
            t.start()
        for t in th:
            t.join()
        hist = {str(c): codes.count(c) for c in set(codes)}
        self.check("overload", set(codes) <= {200, 429} and all(retry) and codes.count(200) >= 1, statuses=hist)

    def disconnect(self):
        before = self.tokens()
        body = json.dumps(self.chat(max_tokens=2000, stream=True)).encode()
        for stream in (True, False):
            for _ in range(3):
                s = self.connect()
                b = body if stream else json.dumps(self.chat(max_tokens=2000)).encode()
                s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: " + self.authority + b"\r\n" +
                          (f"Authorization: Bearer {self.key}\r\n".encode() if self.key else b"") +
                          b"Content-Type: application/json\r\nContent-Length: " + str(len(b)).encode() + b"\r\n\r\n" + b)
                time.sleep(0.2)
                s.close()
        time.sleep(2)
        moved = self.tokens() - before
        time.sleep(2)
        later = self.tokens() - before - moved  # a server still generating for the dropped clients keeps counting
        t0 = time.monotonic()
        r = httpx.post(self.url + "/v1/completions", json={"model": self.model, "prompt": "x", "max_tokens": 4},
                       headers=self.h, timeout=120)
        # each client was connected 0.2 s: at a few hundred tokens/s it may have produced ~100, plus detection
        self.check("disconnect", r.status_code == 200 and moved <= 6 * 160 and later == 0,
                   tokens_after_6_dropped_clients=moved, tokens_in_the_next_2s=later, next_request=r.status_code,
                   next_seconds=round(time.monotonic() - t0, 2))

    def slowloris(self):
        socks = []
        for _ in range(40):
            try:
                s = self.connect(5)
                s.sendall(b"GET /healthz HTTP/1.1\r\nHost: " + self.authority + b"\r\n")
                socks.append(s)
            except OSError:
                break
        stop = threading.Event()

        def dribble():  # keep every connection alive with a header byte every 0.5 s, never finishing the request
            while not stop.wait(0.5):
                for s in socks:
                    try:
                        s.sendall(b"X")
                    except OSError:
                        pass
        th = threading.Thread(target=dribble, daemon=True)
        th.start()
        worst, ok = 0.0, True
        for _ in range(8):  # probes over ~6 s of dribbling
            t0 = time.monotonic()
            ok &= self.healthy(timeout=2.0)
            worst = max(worst, time.monotonic() - t0)
            time.sleep(0.75)
        stop.set()
        th.join()
        for s in socks:
            s.close()
        self.check("slowloris", ok and worst < 2.0, open_slow_connections=len(socks), worst_healthz_seconds=round(worst, 3))

    def stall(self):
        s = self.connect()
        s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
        b = json.dumps(self.chat(max_tokens=2000, stream=True, logprobs=True, top_logprobs=20)).encode()
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: " + self.authority + b"\r\n" +
                  (f"Authorization: Bearer {self.key}\r\n".encode() if self.key else b"") +
                  b"Content-Type: application/json\r\nContent-Length: " + str(len(b)).encode() + b"\r\n\r\n" + b)
        first = status_of(s, timeout=60)  # the stream must have started: only the status line is read
        # never read again: 2,000 tokens with 20 alternatives each is megabytes of events, far past the socket buffers, so a
        # server that writes from its engine would be blocked by now; probe twice, 3 s apart, with the client stalled
        time.sleep(3.0)
        t0 = time.monotonic()
        codes = []
        for _ in range(2):
            deadline = time.monotonic() + 60
            code = None
            while time.monotonic() < deadline:
                r = httpx.post(self.url + "/v1/completions", json={"model": self.model, "prompt": "x", "max_tokens": 4},
                               headers=self.h, timeout=60)
                code = r.status_code if time.monotonic() <= deadline else "late"
                if code in (200, "late"):
                    break
                time.sleep(1)
            codes.append(code)
            time.sleep(3.0)
        dt = time.monotonic() - t0
        s.close()
        self.check("stall", first == 200 and codes == [200, 200], stream=first, next_requests=codes, seconds=round(dt, 2))

    def survive(self):
        r = httpx.post(self.url + "/v1/chat/completions", json=self.chat(), headers=self.h, timeout=120)
        m = httpx.get(self.url + "/metrics", headers=self.h, timeout=10)
        self.check("survive", self.healthy() and r.status_code == 200 and m.status_code == 200, chat=r.status_code)


def spawn(kind, args):
    port = socket.socket()
    port.bind(("127.0.0.1", 0))
    p_no = port.getsockname()[1]
    port.close()
    key = "gate-" + os.urandom(16).hex()
    kf = Path(tempfile.mkdtemp()) / "key"
    kf.write_text(key + "\n")
    os.chmod(kf, 0o600)
    common = ["--model-dir", args.model_dir, "--port", str(p_no), "--model-id", args.model, "--api-key-file", str(kf),
              "--max-queue", "2", "--rate-per-minute", "0", "--max-len", str(args.max_len)]
    if kind == "native":
        eng = ["--fake-engine", args.fake_engine, "--fake-delay-ms", "2"] if args.fake_engine else ["--cbin", args.cbin]
        cmd = [str(ROOT / "build/carthage-server"), *common, *eng]
    else:
        if args.fake_engine:
            raise SystemExit("--spawn python needs --cbin (the fake engine lives in the tests)")
        cmd = [sys.executable, str(ROOT / "tools/serve.py"), *common, "--cbin", args.cbin]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    url = f"http://127.0.0.1:{p_no}"
    for _ in range(600):
        try:
            if httpx.get(url + "/healthz", timeout=1).status_code == 200:
                break
        except httpx.HTTPError:
            time.sleep(0.2)
    return proc, url, key


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url")
    ap.add_argument("--key-file")
    ap.add_argument("--spawn", choices=["native", "python"])
    ap.add_argument("--model-dir")
    ap.add_argument("--cbin")
    ap.add_argument("--fake-engine")
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--model", default="qwen3")
    ap.add_argument("--malformed", type=int, default=3000)
    ap.add_argument("--quick", action="store_true", help="fewer malformed requests allowed; the report is not a gate PASS")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.malformed < 3000 and not a.quick:
        raise SystemExit("the gate sends at least 3,000 malformed requests (--quick for a shorter, non-gate run)")
    proc = None
    if a.spawn:
        proc, url, key = spawn(a.spawn, a)
    else:
        url, key = a.url, (Path(a.key_file).read_text().split("\n")[0].strip() if a.key_file else None)
    g = Gate(url, key, a.model)
    try:
        for step in (g.auth, lambda: g.malformed(a.malformed), g.limits, g.overload, g.disconnect, g.slowloris, g.stall,
                     g.survive):
            step()
        crashed = proc is not None and proc.poll() is not None
        g.check("process", not crashed, exit_code=proc.poll() if proc else None)
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(40)
            except subprocess.TimeoutExpired:
                proc.kill()
    verdict = all(r["pass"] for r in g.results.values())
    label = ("PASS" if not a.quick else "PASS (quick: not a gate result)") if verdict else "FAIL"
    report = {"server": a.spawn or url, "engine": "fake" if a.fake_engine else (a.cbin or "external"),
              "malformed_requests": a.malformed, "checks": g.results, "verdict": label}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=1) + "\n")
    print(f"hardening gate: {report['verdict']} -> {a.out}")
    sys.exit(0 if verdict else 1)


if __name__ == "__main__":
    main()

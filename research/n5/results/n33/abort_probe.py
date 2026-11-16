#!/usr/bin/env python3
"""N5 G448 (a): what a client abort during a long prefill costs on the served 30B (G410 stops the prefill between
groups and keeps the rows done).

  python3 tools/measuring_lock.py run -- python3 research/n5/results/n33/abort_probe.py WORK OUT.json [--engine fake]

The server is the E2E harness's own (e2e1.start_server). Steps: a long prompt (about --tokens prompt tokens, counted by
the server) is streamed and the connection closed after --drop-s seconds; then a short request is sent at once and the
time to its first event is the abort latency; then the long prompt again, whose cache_read_input_tokens are the rows
the aborted prefill kept. --engine fake is the dry run (its prefill is --fake-prefill-ms per 512 rows).
"""
import argparse
import importlib.util
import json
import socket
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
SPEC = importlib.util.spec_from_file_location("e2e1", ROOT / "research/n5/results/claude_backend/e2e1/e2e1.py")
assert SPEC and SPEC.loader
e2e1 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(e2e1)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def body(text: str, stream: bool = True, max_tokens: int = 16) -> dict:
    return {"model": e2e1.ALIAS, "max_tokens": max_tokens, "stream": stream,
            "messages": [{"role": "user", "content": text}]}


def post(port: int, path: str, b: dict) -> urllib.request.Request:
    return urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(b).encode(), method="POST",
                                  headers={"content-type": "application/json", "x-api-key": e2e1.KEY,
                                           "anthropic-version": "2023-06-01"})


def count(port: int, text: str) -> int:
    with urllib.request.urlopen(post(port, "/v1/messages/count_tokens", body(text)), timeout=60) as r:
        return json.loads(r.read())["input_tokens"]


def first_event(port: int, b: dict, timeout: float) -> tuple[float, dict]:
    """Seconds to the first non-ping event, and the message_start usage (streams to the end)."""
    t0 = time.monotonic()
    first, usage = None, {}
    with urllib.request.urlopen(post(port, "/v1/messages", b), timeout=timeout) as r:
        for line in r:
            s = line.decode().strip()
            if s.startswith("event: ") and s != "event: ping" and first is None:
                first = time.monotonic() - t0
            if s.startswith("data: ") and '"message_start"' in s:
                usage = json.loads(s[6:])["message"]["usage"]
    return (first if first is not None else -1.0), usage


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("work", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--engine", default="30b", choices=["30b", "fake"])
    ap.add_argument("--tokens", type=int, default=20000)
    ap.add_argument("--drop-s", type=float, default=10.0)
    a = ap.parse_args()
    a.work.mkdir(parents=True)
    port = free_port()
    if a.engine == "fake":
        p, cmd, _ = e2e1.start_server("fake", a.work, port, "Done.")
        p.terminate()
        p.wait(30)
        import subprocess  # the fake again, with a stoppable prefill: 300 ms per 512 rows
        p = subprocess.Popen([*cmd, "--fake-prefill-ms", "300"], stdout=subprocess.DEVNULL,
                             stderr=(a.work / "server.err").open("w"))
        for _ in range(100):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=1)
                break
            except OSError:
                time.sleep(0.2)
    else:
        p, _, _ = e2e1.start_server("30b", a.work, port, "")
    try:
        unit = "def f%d(x):\n    return x * %d + 1\n\n"
        text, n = "", 0
        while True:  # grow to about the asked size, counted by the server's own tokenizer
            text += "".join(unit % (i, i) for i in range(n, n + 200))
            n += 200
            if count(port, text) >= a.tokens:
                break
        tokens = count(port, text)

        def drop(t: str) -> float:  # the client gives up after drop_s: the connection closes
            t0 = time.monotonic()
            try:
                urllib.request.urlopen(post(port, "/v1/messages", body(t)), timeout=a.drop_s).read()
            except OSError:
                pass
            return time.monotonic() - t0
        # cycle 1: the abort latency (a short request right after the drop; it replaces the cached prompt)
        dropped = drop(text)
        latency, _ = first_event(port, body("Say OK."), 600)
        # cycle 2: the rows kept (the same long prompt right after a drop of it)
        drop(text)
        again, usage = first_event(port, body(text), 900)
        rec = {"engine": a.engine, "prompt_tokens": tokens, "drop_s": round(dropped, 2),
               "abort_latency_s": round(latency, 2), "repeat_first_event_s": round(again, 2),
               "repeat_cache_read": usage.get("cache_read_input_tokens"), "load": open("/proc/loadavg").read().split()[:3]}
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(rec, indent=1) + "\n")
        print(json.dumps(rec))
    finally:
        p.terminate()
        p.wait(60)


if __name__ == "__main__":
    main()

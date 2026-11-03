"""X5 P3 open-loop serving benchmark on the 7B: streaming greedy chat requests arrive as a Poisson process (fixed seed,
the same arrival times and messages for every engine) at a given rate; per request the time to first token, its decode
rate (tokens after the first / time from the first to the last token) and its worst inter-token gap; per run p50 / p95
of those, aggregate throughput (all tokens / the span from the first arrival to the last finish), peak device memory.
Engines: carthage-server --bpts (slots 1 = the single-stream server; slots N = continuous batching, X5 P3) and
llama-server at its tuned 7B config (fa on, -ngl 20, 6 threads) with -np N; both apply the Qwen2.5 chat template.
  python3 tools/measuring_lock.py run -- python3 research/x5/load_bench.py OUT.jsonl [SPEC ...]
SPEC: carthage:SLOTS:LO_MB:MAX_LEN[:PIECE[:STREAM]] (PIECE: CARTHAGE_BATCH_PIECE; STREAM: --bpts-stream-layers) or llama:NP (default: carthage:1:240:2048 carthage:4:240:1024 llama:1 llama:4).
Every run records its peak device memory; a run above the 3,400 MiB cap is not a valid configuration.
"""
import json
import os
import random
import statistics as st
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, List

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research/x5"))
sys.path.insert(0, str(ROOT / "bench/baselines"))
import agent_run  # noqa: E402

ASKS = [
    "Write a Python function that checks whether a string is a palindrome.", "Name three rivers in Africa.",
    "What is 17 times 23? Answer with the number.", "Explain in two sentences what a hash map is.",
    "Give a JSON object with keys name and age for a 30-year-old called Ana.", "Translate 'good morning' into French.",
    "List the planets of the solar system in order.", "Write a haiku about the sea.",
    "What does HTTP status 404 mean?", "Summarise the plot of Romeo and Juliet in one sentence.",
    "Write a SQL query that counts the rows of a table named orders.", "Give two synonyms of quick.",
    "Rewrite this sentence in the passive voice: The cat chased the mouse.", "What is the capital of Australia?",
    "Write a bash command that counts the lines of every .py file in a directory.", "Why is the sky blue? Be brief.",
]
MAX_TOKENS, N_REQ = 128, 16
if os.environ.get("LOAD_LONG") == "1":  # agent-like long inputs: a 2,200-character excerpt of docs/ROADMAP.md + a question
    _doc = (ROOT / "docs/ROADMAP.md").read_text()
    ASKS = [f"{_doc[3000 * i:3000 * i + 2200]}\nIn one sentence, what is the main point of the text above?" for i in range(16)]


def used_mib():
    q = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True,
                       text=True).stdout.split()
    return float(q[0]) if q else -1.0


def stream_chat(url, model, text):
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": text}], "max_tokens": MAX_TOKENS,
                       "temperature": 0, "repetition_penalty": 1, "stream": True}).encode()
    req = urllib.request.Request(url + "/v1/chat/completions", body, {"Content-Type": "application/json"})
    t0, times = time.perf_counter(), []
    with urllib.request.urlopen(req, timeout=900) as r:
        for raw in r:
            line = raw.strip()
            if not line.startswith(b"data:") or line == b"data: [DONE]":
                continue
            ch = json.loads(line[5:]).get("choices") or []
            if ch and (ch[0].get("delta") or {}).get("content"):
                times.append(time.perf_counter() - t0)
    return t0, times


def open_loop(url, model, rate, seed=7):
    rnd = random.Random(seed)
    at, t = [], 0.0
    for _ in range(N_REQ):
        t += rnd.expovariate(rate)
        at.append(t)
    res: List[Any] = [None] * N_REQ
    peak = [used_mib()]
    start = time.perf_counter()

    def go(i):
        time.sleep(max(0.0, start + at[i] - time.perf_counter()))
        res[i] = stream_chat(url, model, ASKS[i % len(ASKS)])
    th = [threading.Thread(target=go, args=(i,)) for i in range(N_REQ)]
    for x in th:
        x.start()
    while any(x.is_alive() for x in th):
        peak.append(used_mib())
        time.sleep(0.5)
    for x in th:
        x.join()
    ttft = [r[1][0] for r in res if r[1]]
    dec = [(len(r[1]) - 1) / (r[1][-1] - r[1][0]) for r in res if len(r[1]) > 2]
    gap = [max(b - a for a, b in zip(r[1], r[1][1:], strict=False)) for r in res if len(r[1]) > 2]
    gaps = [b - a for r in res for a, b in zip(r[1], r[1][1:], strict=False)]  # every inter-token gap
    lat = [r[1][-1] for r in res if r[1]]  # a request's whole time (send -> last token)
    end = max(r[0] + r[1][-1] for r in res if r[1])
    q = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))]  # noqa: E731
    return {"rate": rate, "requests": N_REQ, "tokens": sum(len(r[1]) for r in res),
            "ttft_p50": round(q(ttft, 0.5), 3), "ttft_p95": round(q(ttft, 0.95), 3),
            "decode_tok_s_p50": round(st.median(dec), 2), "decode_tok_s_p5": round(q(dec, 0.05), 2),
            "gap_p95_ms": round(q(gap, 0.95) * 1e3, 1), "all_gaps_p50_ms": round(q(gaps, 0.5) * 1e3, 1),
            "all_gaps_p95_ms": round(q(gaps, 0.95) * 1e3, 1), "all_gaps_p99_ms": round(q(gaps, 0.99) * 1e3, 1),
            "latency_p50": round(q(lat, 0.5), 2), "latency_p95": round(q(lat, 0.95), 2),
            "aggregate_tok_s": round(sum(len(r[1]) for r in res) / (end - start), 2), "peak_mib": max(peak)}


def run_carthage(slots, rates, out, lo=240, max_len=2048, piece=0, stream=0):
    """slots 1: the single-stream server; slots N: continuous batching, N sequences of max_len each."""
    port = agent_run.port()
    cbin, model = ROOT / "models/cbin/qwen2.5-7b-bpts-gptq-had.cbin", ROOT / "models/hf/Qwen2.5-1.5B-Instruct"
    args = [str(ROOT / "build/carthage-server"), "--model-dir", str(model), "--cbin", str(cbin), "--bpts", "--reuse", "64",
            "--max-len", str(max_len), "--lo-cache-mb", str(lo), "--insecure-local", "--port", str(port), "--model-id", "m",
            "--rate-per-minute", "0", "--max-queue", "64"] + (["--bpts-slots", str(slots)] if slots > 1 else []) + \
            (["--bpts-stream-layers", str(stream)] if stream else [])
    env = dict(os.environ, **agent_run.ENV7, CARTHAGE_BATCH_PIECE=str(piece), VRAM_KILL_MB=os.environ.get("VRAM_KILL_MB", "3400"))
    p = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, env=env)
    url = f"http://127.0.0.1:{port}"
    try:
        agent_run.wait(url, p)
        stream_chat(url, "m", "Hello")  # warm-up
        for rate in rates:
            r = {"engine": f"carthage_slots{slots}_lo{lo}_len{max_len}_piece{piece}_stream{stream}", **open_loop(url, "m", rate)}
            out.write(json.dumps(r) + "\n")
            out.flush()
            print(json.dumps(r), flush=True)
    finally:
        p.terminate()
        p.communicate(timeout=60)


def run_llama(np_, rates, out):
    from adapter_llamacpp import Adapter
    from engines import LLAMA_NEW
    a = Adapter(agent_run.G7, {"bin": LLAMA_NEW, "gguf": agent_run.G7, "fa": "on", "ngl": 20, "threads": 6, "np": np_,
                               "ctx_per_slot": 1024, "extra": ["--jinja"]})
    url = f"http://127.0.0.1:{a.port}"
    try:
        stream_chat(url, "m", "Hello")
        for rate in rates:
            r = {"engine": f"llama_np{np_}", **open_loop(url, "m", rate)}
            out.write(json.dumps(r) + "\n")
            out.flush()
            print(json.dumps(r), flush=True)
    finally:
        a.close()


if __name__ == "__main__":
    rates = [float(x) for x in os.environ.get("LOAD_RATES", "0.2,0.5,1.0").split(",")]
    specs = sys.argv[2:] or ["carthage:1:240:2048", "carthage:4:240:1024", "llama:1", "llama:4"]
    with open(sys.argv[1], "w") as f:
        for spec in specs:
            kind, *v = spec.split(":")
            if kind == "carthage":
                run_carthage(int(v[0]), rates, f, lo=int(v[1]), max_len=int(v[2]), piece=int(v[3]) if len(v) > 3 else 0,
                             stream=int(v[4]) if len(v) > 4 else 0)
            else:
                run_llama(int(v[0]), rates, f)

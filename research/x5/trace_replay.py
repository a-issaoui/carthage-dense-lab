"""X5 resource-aware serving: pinned multi-user traces replayed against carthage-server under scheduling policies, with
the numerics mode FIXED (one LO cache for every policy, GER for any streamed layer), so every request's answer must be
the same under every policy - checked - while the policies trade latency for throughput.

  python3 research/x5/trace_replay.py make            -> research/x5/traces/{chat,agent_long,mixed}.json (once, pinned)
  python3 tools/measuring_lock.py run -- python3 research/x5/trace_replay.py run OUT.jsonl TRACE POLICY [POLICY ...]
POLICY: name=slots:max_len[:piece[:K-policy[:stream]]] (K-policy "3-1-1-0" -> CARTHAGE_BATCH_K "3,1,1,0"; the SJF
admission screen of queue 43 used a sixth field, since removed with the knob: it failed its gate).
Per request: arrival offset, TTFT, every inter-token gap, latency (arrival -> last token), the answer's text; per run:
p50 / p95 / p99 of TTFT, gaps and latency, aggregate tok/s (tokens / (last finish - first arrival)), per-request
decode p50, peak device memory. Greedy, max_tokens 128, repetition_penalty 1, streaming chat completions.
"""
import json
import os
import random
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research/x5"))
TRACES = ROOT / "research/x5/traces"
LO = 120  # the fixed numerics mode: LO 120 fits every policy below under the 3,400 MiB cap


def make():
    import load_bench as lb
    doc = (ROOT / "docs/ROADMAP.md").read_text()
    longs = [f"{doc[3000 * i:3000 * i + 2200]}\nIn one sentence, what is the main point of the text above?" for i in range(16)]
    rnd = random.Random(20261102)

    def arrivals(n, rate):
        t, out = 0.0, []
        for _ in range(n):
            t += rnd.expovariate(rate)
            out.append(round(t, 3))
        return out
    TRACES.mkdir(parents=True, exist_ok=True)
    traces = {
        "chat": [{"t": t, "text": lb.ASKS[i % len(lb.ASKS)]} for i, t in enumerate(arrivals(24, 1.0))],
        "agent_long": [{"t": t, "text": longs[i]} for i, t in enumerate(arrivals(16, 0.4))],
        "mixed": [{"t": t, "text": (lb.ASKS[i // 2 % len(lb.ASKS)] if i % 2 == 0 else longs[i // 2 % 16])}
                  for i, t in enumerate(arrivals(24, 0.8))],
    }
    for name, reqs in traces.items():
        (TRACES / f"{name}.json").write_text(json.dumps({"name": name, "seed": 20261102, "max_tokens": 128,
                                                          "requests": reqs}, indent=1) + "\n")
        print(name, len(reqs), "requests, last arrival", reqs[-1]["t"], "s")


def used_mib():
    q = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True,
                       text=True).stdout.split()
    return float(q[0]) if q else -1.0


def stream_chat(url, text, max_tokens):
    body = json.dumps({"model": "m", "messages": [{"role": "user", "content": text}], "max_tokens": max_tokens,
                       "temperature": 0, "repetition_penalty": 1, "stream": True}).encode()
    req = urllib.request.Request(url + "/v1/chat/completions", body, {"Content-Type": "application/json"})
    t0, times, parts = time.perf_counter(), [], []
    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            line = raw.strip()
            if not line.startswith(b"data:") or line == b"data: [DONE]":
                continue
            ch = json.loads(line[5:]).get("choices") or []
            c = ch and (ch[0].get("delta") or {}).get("content")
            if c:
                times.append(time.perf_counter() - t0)
                parts.append(c)
    return times, "".join(parts)


def q(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(p * len(v)))] if v else None


def run_policy(trace, policy, out):
    import agent_run
    name, spec = policy.split("=")
    v = spec.split(":")
    slots, max_len = int(v[0]), int(v[1])
    piece = int(v[2]) if len(v) > 2 else 0
    kpol = v[3].replace("-", ",") if len(v) > 3 and v[3] else ""
    stream = int(v[4]) if len(v) > 4 and v[4] else 0
    port = agent_run.port()
    args = [str(ROOT / "build/carthage-server"), "--model-dir", str(ROOT / "models/hf/Qwen2.5-1.5B-Instruct"), "--cbin",
            str(ROOT / "models/cbin/qwen2.5-7b-bpts-gptq-had.cbin"), "--bpts", "--reuse", "64", "--max-len", str(max_len),
            "--lo-cache-mb", str(LO), "--insecure-local", "--port", str(port), "--model-id", "m", "--rate-per-minute", "0",
            "--max-queue", "64", "--vram-cap-mib", os.environ.get("VRAM_KILL_MB", "3400")]
    if slots > 1:
        args += ["--bpts-slots", str(slots)]
    if stream:
        args += ["--bpts-stream-layers", str(stream)]
    env = dict(os.environ, **agent_run.ENV7, CARTHAGE_BATCH_PIECE=str(piece))
    if kpol:
        env["CARTHAGE_BATCH_K"] = kpol
    p = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, env=env)
    url = f"http://127.0.0.1:{port}"
    try:
        agent_run.wait(url, p)
        stream_chat(url, "Hello", 8)  # warm-up
        reqs = trace["requests"]
        res = [None] * len(reqs)
        peak = [used_mib()]
        start = time.perf_counter()

        def go(i):
            time.sleep(max(0.0, start + reqs[i]["t"] - time.perf_counter()))
            sent = time.perf_counter() - start
            times, text = stream_chat(url, reqs[i]["text"], trace["max_tokens"])
            res[i] = (sent, times, text)
        th = [threading.Thread(target=go, args=(i,)) for i in range(len(reqs))]
        for x in th:
            x.start()
        while any(x.is_alive() for x in th):
            peak.append(used_mib())
            time.sleep(0.5)
        for x in th:
            x.join()
    finally:
        p.terminate()
        p.communicate(timeout=60)
    ttft = [r[1][0] for r in res if r[1]]
    gaps = [b - a for r in res for a, b in zip(r[1], r[1][1:], strict=False)]
    lat = [r[1][-1] for r in res if r[1]]
    dec = [(len(r[1]) - 1) / (r[1][-1] - r[1][0]) for r in res if len(r[1]) > 2]
    tokens = sum(len(r[1]) for r in res)
    end = max(r[0] + r[1][-1] for r in res if r[1])
    row = {"trace": trace["name"], "policy": name, "spec": spec, "requests": len(res), "tokens": tokens,
           "ttft_p50": q(ttft, 0.5), "ttft_p95": q(ttft, 0.95), "ttft_p99": q(ttft, 0.99),
           "gap_p50_ms": 1e3 * q(gaps, 0.5), "gap_p95_ms": 1e3 * q(gaps, 0.95), "gap_p99_ms": 1e3 * q(gaps, 0.99),
           "lat_p50": q(lat, 0.5), "lat_p95": q(lat, 0.95), "lat_p99": q(lat, 0.99),
           "decode_p50": q(dec, 0.5), "aggregate_tok_s": tokens / end, "peak_mib": max(peak),
           "answers": [r[2] for r in res]}
    out.write(json.dumps(row) + "\n")
    out.flush()
    print(json.dumps({k: (round(x, 3) if isinstance(x, float) else x) for k, x in row.items() if k != "answers"}), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make()
    else:
        trace = json.loads((TRACES / f"{sys.argv[3]}.json").read_text())
        with open(sys.argv[2], "a") as f:
            for pol in sys.argv[4:]:
                run_policy(trace, pol, f)

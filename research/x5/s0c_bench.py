"""X5 PLAN step 0c: time to first token on later turns of an agent conversation, with each engine's prefix reuse.

The recorded agent conversations (research/x5/b1_traces.py, three turns, each turn's prompt holding the previous turns)
are replayed in order. Turn 0 generates its recorded length; turns 1 and 2 are timed to their first token (one token
generated) twice: warm (the engine's reuse on: Carthage cdense prompt-prefix reuse at 64-token alignment, which reuses
earlier PROMPT rows only and stays bit-identical; llama.cpp cache_prompt, which also reuses generated tokens) and cold
(reuse off); Carthage also runs h03: warm plus X5 H03 idle-time re-prefill (after each turn, cdense_warm of its prompt +
its generated tokens, untimed, so the next turn reuses the previous answer too). TTFT = Carthage stats prefill_ms / llama.cpp timings.prompt_ms (engine side) and the client wall time of
the one-token request. One JSON line per (engine, turn, mode, conversation) to OUT.

  python3 tools/measuring_lock.py run -- python3 research/x5/s0c_bench.py carthage TRACES OUT
  python3 tools/measuring_lock.py run -- python3 research/x5/s0c_bench.py llamacpp TRACES OUT GGUF [on|off (flash attn)] [UB]
"""
import http.client
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench/baselines"))


def conversations(T):
    conv = defaultdict(dict)
    for r in T["rows"]:
        if r["cls"] == "agent":
            conv[r["name"]][r["turn"]] = r
    return [[c[t] for t in sorted(c)] for c in conv.values() if len(c) == 3]


def emit(out, rec):
    with open(out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)


def carthage(T, out):
    from runtime import native_dense
    e = native_dense.NativeDense(str(ROOT / T["cbin"]), 4096)
    def turn(r, h03):
        out = []
        e.stream(r["prompt"], len(r["out"]), T["eos"], on_token=lambda t: out.append(t) or True)
        if h03:
            e.warm(list(r["prompt"]) + out)  # idle time: not part of any TTFT
    for mode, align in (("h03", 64), ("warm", 64), ("cold", 0)):
        e.set_reuse(align)
        for conv in conversations(T):
            turn(conv[0], mode == "h03")
            for r in conv[1:]:
                t0 = time.perf_counter()
                _, s = e.stream(r["prompt"], 1, T["eos"])
                wall = time.perf_counter() - t0
                emit(out, {"engine": "carthage", "traces": T["cbin"], "conv": r["name"], "turn": r["turn"], "mode": mode,
                           "prompt": len(r["prompt"]), "reused": s["reused"], "ttft_ms": round(s["prefill_ms"], 2),
                           "wall_ms": round(wall * 1e3, 2)})
                turn(r, mode == "h03")  # the turn itself (its prompt becomes the cached one)
    e.set_reuse(0)
    e.close()


def llamacpp(T, out, gguf, fa="off", ub=512):
    from adapter_llamacpp import Adapter
    from engines import LLAMA_NEW
    a = Adapter(gguf, {"bin": LLAMA_NEW, "gguf": gguf, "ctx_per_slot": 4096, "fa": fa, "ub": ub})

    def req(ids, n, cache):
        body = json.dumps({"prompt": list(ids), "n_predict": n, "stream": False, "cache_prompt": cache,
                           "ignore_eos": True, "temperature": 0.0, "top_k": 1, "samplers": ["top_k"], "seed": 0})
        c = http.client.HTTPConnection("127.0.0.1", a.port, timeout=900)
        c.request("POST", "/completion", body, {"Content-Type": "application/json"})
        return json.loads(c.getresponse().read())
    try:
        req(conversations(T)[0][0]["prompt"][:64], 4, False)  # warm-up
        for mode, cache in (("warm", True), ("cold", False)):
            for conv in conversations(T):
                r0 = conv[0]
                req(r0["prompt"], len(r0["out"]), cache)
                for r in conv[1:]:
                    t0 = time.perf_counter()
                    res = req(r["prompt"], 1, cache)
                    wall = time.perf_counter() - t0
                    tm = res["timings"]
                    emit(out, {"engine": "llamacpp", "traces": gguf, "fa": fa, "ub": ub, "conv": r["name"], "turn": r["turn"], "mode": mode,
                               "prompt": len(r["prompt"]), "reused": tm.get("cache_n", 0),
                               "ttft_ms": round(tm["prompt_ms"], 2), "wall_ms": round(wall * 1e3, 2)})
                    req(r["prompt"], len(r["out"]), cache)
    finally:
        a.close()


if __name__ == "__main__":
    eng, tr, out = sys.argv[1], sys.argv[2], sys.argv[3]
    T = json.loads(Path(tr).read_text())
    if eng == "carthage":
        carthage(T, out)
    else:
        llamacpp(T, out, sys.argv[4], sys.argv[5] if len(sys.argv) > 5 else "off", int(sys.argv[6]) if len(sys.argv) > 6 else 512)

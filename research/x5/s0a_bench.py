"""X5 PLAN step 0a: fair single-stream decode benchmark on recorded traces, Carthage vs llama.cpp, each engine with its
own exact speculation (greedy; drafts verified by the target, so each engine's text is its own plain greedy text).

Every request generates exactly len(trace output) tokens: Carthage stops at the recorded EOS (its output is checked
token for token against the trace), llama.cpp ignores EOS with n_predict = the same count. Prompt caching is off on
both. Per request and mode: one warm-up pass of the whole set, then REPS timed passes; decode tok/s per class =
generated tokens / summed decode time (Carthage stats decode_ms, llama.cpp timings.predicted_ms), plus summed prefill
time and wall time per request. One JSON line per (engine config, class) to OUT.

  python3 tools/measuring_lock.py run -- python3 research/x5/s0a_bench.py carthage TRACES OUT [REPS] [MODES]
  python3 tools/measuring_lock.py run -- python3 research/x5/s0a_bench.py llamacpp TRACES OUT [REPS] GGUF NAME='ARGS' ...
"""
import json
import shlex
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench/baselines"))

CARTHAGE_MODES = {"plain": (0, 3), "lookup": (-8, 3), "suffix16": (-16, 0)}


def emit(out, rec):
    with open(out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps({k: v for k, v in rec.items() if k != "per_request"}), flush=True)


def summarize(engine, config, trace_file, reps, per):
    by = defaultdict(lambda: {"tok": 0, "dec_s": 0.0, "pre_s": 0.0, "wall_s": 0.0, "n": 0, "draft": 0, "acc": 0})
    for r in per:
        a = by[r["cls"]]
        a["tok"] += r["tok"]; a["dec_s"] += r["dec_s"]; a["pre_s"] += r["pre_s"]; a["wall_s"] += r["wall_s"]
        a["n"] += 1; a["draft"] += r.get("draft", 0); a["acc"] += r.get("acc", 0)
    return [{"engine": engine, "config": config, "traces": trace_file, "reps": reps, "cls": c,
             "decode_tok_s": round(a["tok"] / a["dec_s"], 2), "total_tok_s": round(a["tok"] / a["wall_s"], 2),
             "decode_s": round(a["dec_s"], 3), "prefill_s": round(a["pre_s"], 3), "wall_s": round(a["wall_s"], 3),
             "tokens": a["tok"], "requests": a["n"], "drafted": a["draft"], "accepted": a["acc"]} for c, a in by.items()]


def run_carthage(T, trace_file, out, reps, modes):
    from runtime import native_dense
    e = native_dense.NativeDense(str(ROOT / T["cbin"]), 4096)
    for mode in modes:
        k, ng = CARTHAGE_MODES[mode]
        e.set_lookup(k, ng)
        per = []
        for rep in range(reps + 1):
            for r in T["rows"]:
                got = []
                t0 = time.perf_counter()
                _, s = e.stream(r["prompt"], len(r["out"]), T["eos"], on_token=lambda t, got=got: got.append(t) or True)
                wall = time.perf_counter() - t0
                if got != r["out"]:
                    raise SystemExit(f"carthage {mode}: {r['cls']} {r['name']} t{r['turn']} differs from the trace")
                if rep:  # rep 0 warms up
                    per.append({"cls": r["cls"], "tok": len(got) - 1, "dec_s": s["decode_ms"] / 1e3,
                                "pre_s": s["prefill_ms"] / 1e3, "wall_s": wall})
        for rec in summarize("carthage", mode, trace_file, reps, per):
            emit(out, rec)
    e.set_lookup(0)
    e.close()


def complete(a, ids, n):
    """One greedy, non-streamed /completion of exactly n tokens (EOS ignored, no prompt cache): tokens and timings."""
    import http.client
    body = json.dumps({"prompt": list(ids), "n_predict": n, "stream": False, "cache_prompt": False, "ignore_eos": True,
                       "temperature": 0.0, "top_k": 1, "samplers": ["top_k"], "return_tokens": True, "seed": 0})
    c = http.client.HTTPConnection("127.0.0.1", a.port, timeout=900)
    c.request("POST", "/completion", body, {"Content-Type": "application/json"})
    return json.loads(c.getresponse().read())


def run_llamacpp(T, trace_file, out, reps, gguf, configs):
    from adapter_llamacpp import Adapter
    from engines import LLAMA_NEW
    for name, extra in configs:
        a = Adapter(gguf, {"bin": LLAMA_NEW, "gguf": gguf, "ctx_per_slot": 4096, "fa": "off", "extra": extra})
        try:
            per = []
            for rep in range(reps + 1):
                for r in (T["rows"][:3] if rep == 0 else T["rows"]):  # warm-up: three requests
                    n = len(r["out"])
                    t0 = time.perf_counter()
                    res = complete(a, r["prompt"], n)  # not streamed: a stream can withhold its last tokens
                    wall = time.perf_counter() - t0
                    tm = res["timings"]
                    if len(res["tokens"]) != n or tm["predicted_n"] != n:
                        raise SystemExit(f"llama.cpp {name}: {r['cls']} {r['name']} gave {len(res['tokens'])} of {n} tokens")
                    if rep:
                        # predicted_ms covers n - 1 decode steps after the first token (that one is the prompt pass)
                        per.append({"cls": r["cls"], "tok": n - 1, "dec_s": tm["predicted_ms"] / 1e3,
                                    "pre_s": tm["prompt_ms"] / 1e3, "wall_s": wall,
                                    "draft": tm.get("draft_n", 0), "acc": tm.get("draft_n_accepted", 0)})
            for rec in summarize("llamacpp", name, trace_file, reps, per):
                rec["args"] = a.args
                emit(out, rec)
        finally:
            a.close()


if __name__ == "__main__":
    eng, trace_file, out = sys.argv[1], sys.argv[2], sys.argv[3]
    reps = int(sys.argv[4]) if len(sys.argv) > 4 else 2
    T = json.loads(Path(trace_file).read_text())
    if eng == "carthage":
        run_carthage(T, trace_file, out, reps, (sys.argv[5] if len(sys.argv) > 5 else "plain,lookup,suffix16").split(","))
    else:
        cfgs = [(c.split("=", 1)[0], shlex.split(c.split("=", 1)[1])) for c in sys.argv[6:]]
        run_llamacpp(T, trace_file, out, reps, sys.argv[5], cfgs)

"""X5 tracer (native/trace.h): tracing on (CARTHAGE_TRACE=file) and off give identical tokens, and the semantic log
agrees with the engines' own counters: the dense engine's prepare / warm events carry the rows the stream reports as
reused; the 7B engine logs one line per verification pass, whose accepted counts sum to its stats. Each case runs in
a fresh process (the log file is opened once per process). GPU: run under tools/measuring_lock.py run --."""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from runtime import native_bpts, native_dense  # noqa: E402

DENSE = os.path.join(ROOT, "models/cbin/qwen2.5-1.5b-m0.cbin")
BPTS = os.path.join(ROOT, "models/cbin/qwen2.5-7b-bpts-gptq-had-ao-mse-gh.cbin")
MANIFEST = os.path.join(ROOT, "reports/baselines/reference/qwen2.5-7b/manifest.json")

DENSE_CASE = f"""
import json, sys
sys.path.insert(0, {ROOT!r})
from runtime import native_dense
w1 = json.load(open({MANIFEST!r}))["w1"][0]
e = native_dense.NativeDense({DENSE!r}, 1024)
e.set_reuse(64)
out = []
_, s1 = e.stream(w1[:200], 64, on_token=lambda t: out.append(t) or True)
k = e.warm(w1[:200] + out)
nxt = []
_, s2 = e.stream(w1[:200] + out + w1[300:340], 24, on_token=lambda t: nxt.append(t) or True)
print(json.dumps({{"a": out, "b": nxt, "reused": [s1["reused"], s2["reused"]], "warm_reused": k}}))
"""

BPTS_CASE = f"""
import json, sys
sys.path.insert(0, {ROOT!r})
from runtime import native_bpts
w1 = json.load(open({MANIFEST!r}))["w1"][1]
e = native_bpts.NativeBpts({BPTS!r}, max_len=1024, lo_cache_mb=240)
out = []
_, st = e.stream(w1, 96, K=3, on_token=lambda t: out.append(t) or True)
print(json.dumps({{"tok": out, "passes": st["passes"], "accepted": st["accepted"]}}))
"""


def run(code, trace=None):
    env = dict(os.environ, CARTHAGE_DRAFT_TAU="0.4")
    env.pop("CARTHAGE_TRACE", None)
    if trace:
        env["CARTHAGE_TRACE"] = str(trace)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=900)
    assert r.returncode == 0, r.stderr[-2000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_dense_trace_on_equals_off(tmp_path):
    for p in (DENSE, MANIFEST, native_dense.LIB):
        assert os.path.exists(p), f"missing {p}"  # fail, not skip (ROADMAP V7)
    log = tmp_path / "dense.jsonl"
    off, on = run(DENSE_CASE), run(DENSE_CASE, log)
    assert on == off
    ev = [json.loads(line) for line in log.read_text().splitlines()]
    prep = [e for e in ev if e["event"] == "prepare"]
    warm = [e for e in ev if e["event"] == "warm"]
    assert [e["reused"] for e in prep] == on["reused"] and [e["reused"] for e in warm] == [on["warm_reused"]]
    # 200 prompt rows alone would allow 192 (64-row alignment); the warmed 200 + 64 rows allow 256: the answer was reused
    assert on["reused"][1] >= 256, on["reused"]


def test_bpts_trace_on_equals_off(tmp_path):
    for p in (BPTS, MANIFEST, native_bpts.LIB):
        assert os.path.exists(p), f"missing {p}"
    log = tmp_path / "bpts.jsonl"
    off, on = run(BPTS_CASE), run(BPTS_CASE, log)
    assert on == off
    ev = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(ev) == on["passes"] and sum(e["accepted"] for e in ev) == on["accepted"]
    assert all(len(e["draft"]) == e["k"] and len(e["target"]) == e["k"] + 1 for e in ev)

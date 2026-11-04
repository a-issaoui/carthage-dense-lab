"""N5 G6 (dispatch F7): no CUDA-graph capture inside a request. The one-row graphs (short and long-context class) are
captured at load, the 2..8-row verify graphs when prompt lookup is switched on; the tracer logs every capture
(event graph_capture), and none may follow the first request's prepare event. Tokens are unchanged (tests/test_trace.py:
tracing on / off identical). Each case is a fresh process (the log file is opened once). GPU: run under the lock."""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DENSE = os.path.join(ROOT, "models/cbin/qwen2.5-1.5b-m0.cbin")
TEXT = os.path.join(ROOT, "data/carthage-source-eval.raw")
TOK = os.path.join(ROOT, "models/hf/Qwen2.5-1.5B-Instruct")

CASE = f"""
import sys
sys.path.insert(0, {ROOT!r})
from runtime import native_dense
from runtime.native_tokenizer import NativeTokenizer
ids = NativeTokenizer({TOK!r}).encode(open({TEXT!r}).read()[:20000], add_special_tokens=False)
e = native_dense.NativeDense({DENSE!r}, 2048)
e.set_lookup(-8, 0)
e.stream(ids[:1500], 48, on_token=lambda t: True)   # past position 1024: the long-context class, lookup verify rows
e.stream(ids[:300], 48, on_token=lambda t: True)    # short context
e.close()
"""


def test_no_graph_is_captured_inside_a_request(tmp_path):
    for p in (DENSE, TEXT, TOK):
        assert os.path.exists(p), f"missing {p}"  # fail, not skip (ROADMAP V7)
    log = tmp_path / "trace.jsonl"
    r = subprocess.run([sys.executable, "-c", CASE], env=dict(os.environ, CARTHAGE_TRACE=str(log)),
                       capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout + r.stderr
    ev = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
    kinds = [e.get("event") for e in ev]
    assert "prepare" in kinds and "graph_capture" in kinds, kinds[:20]
    first_request = kinds.index("prepare")
    late = [e for e in ev[first_request:] if e.get("event") == "graph_capture"]
    assert not late, f"captured inside a request: {late}"
    keys = {e["key"] for e in ev if e.get("event") == "graph_capture"}
    assert {2, 3} <= keys and {4, 6, 8} <= keys, keys  # one-row short / long; 2..8-row verify (short class: 2 S)

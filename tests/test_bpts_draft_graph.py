"""X5: the 7B draft chains without their CUDA graphs (the fallback when a graph cannot be instantiated for lack of
device memory; CARTHAGE_DRAFT_GRAPH=0 forces it) launch the same kernels with the same arguments, so the drafts are
the same bits: the fold of every prefill / verification logits row (CARTHAGE_GATE_DIGEST - the verified rows include the
drafted tokens), the greedy tokens of a 1-slot and of a 3-slot batched engine (batched draft graphs per batch size) and
a sampled request's tokens (speculative sampling depends on the drafts) all equal the graph path's; graphs built at
load (CARTHAGE_PREBUILD_GRAPHS=1) equal lazily built ones. GPU: run under
tools/measuring_lock.py run --."""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "build/carthage-bpts")
CBIN = os.path.join(ROOT, "models/cbin/qwen2.5-7b-bpts-gptq-had-ao-mse-gh.cbin")
PROMPTS = os.path.join(ROOT, "research/x5/results/l1_specplain_prompts.json")
BATCH = os.path.join(ROOT, "research/x5/results/batch_prompts.json")
CHILD = r"""
import json, os, sys, threading
sys.path.insert(0, sys.argv[1])
from runtime import native_bpts
ps = [c["prompt"] for c in json.load(open(sys.argv[3]))["cases"]][:3]
def run(e, ids, t=0.0, p=1.0, s=0):
    out = []
    e.stream(ids, 40, K=3, temperature=t, top_p=p, seed=s, on_token=lambda x: out.append(x) or True)
    return out
e = native_bpts.NativeBpts(sys.argv[2], max_len=512, lo_cache_mb=240, slots=3)
res = [None] * 3
def go(i):
    res[i] = run(e, ps[i])
th = [threading.Thread(target=go, args=(i,)) for i in range(3)]
for x in th: x.start()
for x in th: x.join()
sampled = run(e, ps[1], 0.7, 0.9, 1234)
e.close()
print(json.dumps({"batched": res, "sampled": sampled}))
"""


def env(graph, prebuild=False):
    e = dict(os.environ, CARTHAGE_LO_CACHE_MB="240", CARTHAGE_GATE_DIGEST="1", CARTHAGE_DRAFT_TAU="0.4")
    e.pop("CARTHAGE_DRAFT_GRAPH", None)
    e.pop("CARTHAGE_PREBUILD_GRAPHS", None)
    if not graph:
        e["CARTHAGE_DRAFT_GRAPH"] = "0"
    if prebuild:
        e["CARTHAGE_PREBUILD_GRAPHS"] = "1"
    return e


def session(graph):
    with open(PROMPTS) as f:
        cases = [c["prompt"][:900] for c in json.load(f)["cases"]]
    stdin = "".join(f"G 64 {' '.join(map(str, ids))}\n" for ids in cases)
    p = subprocess.run([BIN, "session", CBIN, "3", "1024"], input=stdin, capture_output=True, text=True, env=env(graph),
                       timeout=1800)
    assert p.returncode == 0, p.stderr[-2000:]
    rows = [json.loads(line) for line in p.stdout.splitlines() if line.startswith("{")]
    assert len(rows) == len(cases)
    return [r["tok"] for r in rows], rows[-1]["logits_fnv64"]


def batched(graph, prebuild=False):
    p = subprocess.run([sys.executable, "-c", CHILD, ROOT, CBIN, BATCH], capture_output=True, text=True,
                       env=env(graph, prebuild), timeout=1800)
    assert p.returncode == 0, p.stderr[-2000:]
    return json.loads(p.stdout.strip().splitlines()[-1])


def test_single_slot_drafts_without_the_graph_are_the_same_bits():
    for path in (BIN, CBIN, PROMPTS):
        assert os.path.exists(path), f"missing {path}"  # fail, not skip (ROADMAP V7)
    toks, dig = session(True)
    toks0, dig0 = session(False)
    assert toks0 == toks and dig0 == dig, (dig0, dig)


def test_batched_and_sampled_without_the_graph_equal_the_graph_path():
    assert os.path.exists(BATCH), f"missing {BATCH}"
    a, b = batched(True), batched(False)
    assert all(len(t) == 40 for t in a["batched"]) and len(a["sampled"]) > 0, a
    assert b == a, (a, b)


def test_graphs_built_at_load_equal_lazily_built_ones():
    """CARTHAGE_PREBUILD_GRAPHS=1 (every draft graph at create: per slot, per batch size) - the same captures, earlier."""
    assert batched(True, prebuild=True) == batched(True)

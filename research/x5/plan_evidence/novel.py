"""Passes (= tokens the model had to produce without a correct draft) under P1 suffix k16, per class: the floor of
output work an edit-op / AST format could reach if it emitted only the novel tokens (zero anchor overhead)."""
import json, sys
sys.path.insert(0, "/home/anarchy/Dev/nvidia/research/x5")
import b1_replay as br
from collections import defaultdict
d = json.load(open("/home/anarchy/Dev/nvidia/research/x5/results/b1_traces_q15.json"))
for spec in ("qwen2.5-1.5b-m0:512", "qwen2.5-1.5b-m0:2048"):
    br.COST.clear(); br.COST.update(br.load_cost(spec))
    per = defaultdict(lambda: [0, 0.0, 0])
    for r in d["rows"]:
        n, tc, ps = br.replay(r["prompt"], r["out"], "suffix", 16, 1, 17, None)
        p = per[r["cls"]]; p[0] += n; p[1] += tc; p[2] += ps
    print(spec)
    for c, (n, tc, ps) in per.items():
        print(f"  {c:9s} tokens {n:5d} passes {ps:5d} tok/pass {n/ps:5.2f} cost {tc:7.1f} speedup {n/tc:4.2f} "
              f"avg pass cost {tc/ps:4.2f}  edit-op floor vs suffix spec = {tc/ps:4.2f}x (if only the {ps} novel tokens were emitted at 1-row cost)")

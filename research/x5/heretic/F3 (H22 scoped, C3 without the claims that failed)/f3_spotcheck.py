"""Spot check: 3B GSM8K-D greedy from the batch-1 session binary (gsm8k/d1 driver.jsonl, max_len 2048, 256 tokens, EOS
ignored) vs the bon greedy ids (NativeDense library, max_len 1024, stopped at the stop marker). Both are BATCH 1, so
this is NOT a batched-vs-batch-1 test; it checks that two batch-1 paths of the same artifact agree token for token on
the common prefix (bon greedy length).

  python3 f3_spotcheck.py OUT.json
"""
import json
import sys

ROOT = "/home/anarchy/Dev/nvidia"
d1 = {}
for line in open(f"{ROOT}/reports/baselines/runs/carthage-m0-q25-3b/qwen2.5-3b/gsm8k/d1/driver.jsonl"):
    r = json.loads(line)
    if r["kind"] == "gsm8k":
        d1[r["item"]] = r["tok"]
info = json.loads(open(f"{ROOT}/reports/baselines/runs/carthage-m0-q25-3b/qwen2.5-3b/gsm8k/d1/driver.jsonl").readline())
res = {"d1_args": info["info"]["args"], "items": 0, "identical_prefix": 0, "mismatch": []}
for line in open(f"{ROOT}/research/x5/results/bon/q3b_D.jsonl"):
    if not line.endswith("\n"):
        continue
    b = json.loads(line)
    k, g = b["item"], b["ids"][0]
    a = d1[k][:len(g)]
    res["items"] += 1
    if a == g:
        res["identical_prefix"] += 1
    else:
        first = next(i for i, (x, y) in enumerate(zip(a, g, strict=False)) if x != y) if any(
            x != y for x, y in zip(a, g, strict=False)) else min(len(a), len(g))
        res["mismatch"].append({"item": k, "first_diff": first, "bon_len": len(g), "d1_len": len(d1[k])})
json.dump(res, open(sys.argv[1], "w"), indent=1)
print(res["items"], "items;", res["identical_prefix"], "identical on the bon-greedy prefix;", len(res["mismatch"]), "mismatch")
print(res["mismatch"][:10])

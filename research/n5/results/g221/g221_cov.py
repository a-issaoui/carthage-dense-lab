"""G221: coverage of a frequency-truncated draft vocabulary. Rank token ids by count on a SOURCE stream, then report
the share of an EVAL stream's tokens inside the top N (the draft can never propose a token outside it)."""
import json
import numpy as np
V = 152064
def gsm(path):
    return np.array([t for l in open(path) for r in [json.loads(l)] if r["kind"] == "gsm8k" for t in r["tok"]], dtype=np.int64)
wt = np.fromfile("models/wikitext2-test.qwen25.i32", dtype=np.int32).astype(np.int64)
d1 = gsm("reports/baselines/runs/carthage-bpts-q25-7b/qwen2.5-7b/gsm8k/d1/driver.jsonl")
c1 = gsm("reports/baselines/runs/carthage-bpts-q25-7b/qwen2.5-7b/gsm8k/c1/driver.jsonl")
print(f"tokens: wikitext test {len(wt):,}, GSM8K D outputs {len(d1):,}, GSM8K C outputs {len(c1):,}")
for name, src in [("wikitext", wt), ("D outputs", d1), ("wikitext + D", np.concatenate([wt, d1]))]:
    cnt = np.bincount(src, minlength=V); order = np.argsort(-cnt, kind="stable"); rank = np.empty(V, np.int64); rank[order] = np.arange(V)
    row = []
    for N in (4096, 8192, 16384, 32768, 65536):
        row.append(f"{N//1024}k: C {np.mean(rank[c1] < N)*100:6.2f}%  wt {np.mean(rank[wt] < N)*100:6.2f}%")
    print(f"rank by {name:13s} (distinct seen {np.count_nonzero(cnt):,}) | " + " | ".join(row))

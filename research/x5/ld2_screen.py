"""X5 L-D2 screen analysis: blocks ld2_d0a, ld2_p2k3, ld2_p2k4, ld2_p2k5, ld2_d0b (one session, 3 runs x 3 passages).
Each 2-plane config vs the mean of the bracketing 3-plane depth-0 blocks, paired by (run, passage); the drift between
the two baselines; the best config that is >= +3% and above the drift, or "none", on the last line."""
import json
import statistics as st
from pathlib import Path

R = Path(__file__).resolve().parents[2] / "reports/baselines/runs/carthage-bpts-q25-7b/qwen2.5-7b/w1"


def block(tag):
    rows = map(json.loads, open(R / tag / "driver.jsonl"))
    return {(r["run"], r["passage"]): r["decode"] for r in rows if "decode" in r}


a, b = block("ld2_d0a"), block("ld2_d0b")
base = {k: (a[k] + b[k]) / 2 for k in a if k in b}
drift = st.median(b[k] / a[k] - 1 for k in base)
ma, mb = st.median(a.values()), st.median(b.values())
print(f"baseline drift (d0b / d0a - 1): {drift * 100:+.1f}%  (d0a {ma:.2f}, d0b {mb:.2f} tok/s)")
best, best_g = "none", 0.0
for tag in ("ld2_p2k3", "ld2_p2k4", "ld2_p2k5"):
    v = block(tag)
    g = st.median(v[k] / base[k] - 1 for k in base if k in v)
    print(f"{tag}: median {st.median(v.values()):.2f} tok/s, paired vs 3-plane depth 0 {g * 100:+.1f}%")
    if g >= 0.03 and g > abs(drift) and g > best_g:
        best, best_g = tag, g
print(best)

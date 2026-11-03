"""X5 L-SMP screen analysis (research/x5/PLAN.md): blocks smp_d0a, smp_c14, smp_c28, smp_c56, smp_d0b (one session,
3 runs x 3 passages each). Each capped config is compared with the mean of the two bracketing depth-0 blocks, paired
by (run, passage); prints the median ratio - 1 per config and the drift between the two depth-0 blocks. A config
screens in when its median is >= +3% and above the drift. Writes the best config name (or "none") to stdout's last
line for the queue."""
import json
import statistics as st
from pathlib import Path

R = Path(__file__).resolve().parents[2] / "reports/baselines/runs/carthage-bpts-q25-7b/qwen2.5-7b/w1"


def block(tag):
    rows = map(json.loads, open(R / tag / "driver.jsonl"))
    return {(r["run"], r["passage"]): r["decode"] for r in rows if "decode" in r}


a, b = block("smp_d0a"), block("smp_d0b")
base = {k: (a[k] + b[k]) / 2 for k in a if k in b}
drift = st.median(b[k] / a[k] - 1 for k in base)
ma, mb = st.median(a.values()), st.median(b.values())
print(f"depth-0 drift (d0b / d0a - 1): {drift * 100:+.1f}%  (d0a median {ma:.2f}, d0b {mb:.2f})")
best, best_g = "none", 0.0
for tag in ("smp_c14", "smp_c28", "smp_c56"):
    v = block(tag)
    g = st.median(v[k] / base[k] - 1 for k in base if k in v)
    print(f"{tag}: median {st.median(v.values()):.2f} tok/s, paired vs depth 0 {g * 100:+.1f}%")
    if g >= 0.03 and g > abs(drift) and g > best_g:
        best, best_g = tag, g
print(best)

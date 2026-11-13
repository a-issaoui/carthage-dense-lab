"""Queue 66 read-out (FIXES G332): per-item GSM8K agreement of the three 7B arms that share one fp16 / PA1 baseline.
pa2 = fp16 KV, prefill on PA2 (queue 66); kv8vA = int8 V, prefill on PA2 kv8 (queue 65). CPU only; reads the run
directories. Run from bench/baselines: PYTHONPATH=../../tools:. python3 ../../research/n5/results/q66/overlap.py"""
from math import comb

import gsm8k

G = "../../reports/baselines/runs/carthage-bpts-q25-7b/qwen2.5-7b/gsm8k/"
ARMS = {
    "D": {"fp16": "g208q63_fp16_dce12a91f3bf4c91", "pa2": "g274q66_pa2_D_31f4188527fbad4f",
          "kv8vA": "g208q65_kv8vA_D_041a6724c3e21878"},
    "C": {"fp16": "g208q65_fp16_C_56e5ead33316a442", "pa2": "g274q66_pa2_C_83ffe8560465c3da",
          "kv8vA": "g208q65_kv8vA_C_430b72f3805519ce"},
}
R = {s: {k: gsm8k.results(G + v, s)[0] for k, v in a.items()} for s, a in ARMS.items()}


def sign_p(w: int, lo: int) -> float:
    """Two-sided exact sign test on the discordant pairs."""
    n, k = w + lo, min(w, lo)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def pair(base: str, cand: str) -> None:
    w = lo = n = 0
    for arms in R.values():
        d = arms[cand] - arms[base]
        w += int((d > 0).sum())
        lo += int((d < 0).sum())
        n += len(d)
    print(f"{cand} vs {base}: n {n}, wins {w}, losses {lo}, net {w - lo:+d}, delta {100 * (w - lo) / n:+.2f} pts, "
          f"sign p {sign_p(w, lo):.3f}")


for s, arms in R.items():
    print(s, {k: f"{100 * v.mean():.2f}% ({int(v.sum())} / {len(v)})" for k, v in arms.items()})
pair("fp16", "pa2")
pair("fp16", "kv8vA")
pair("kv8vA", "pa2")
n = sum(len(a["fp16"]) for a in R.values())
for name, base_ok in (("losses", 1), ("wins", 0)):
    p = sum(int(((a["fp16"] == base_ok) & (a["pa2"] != base_ok)).sum()) for a in R.values())
    k = sum(int(((a["fp16"] == base_ok) & (a["kv8vA"] != base_ok)).sum()) for a in R.values())
    both = sum(int(((a["fp16"] == base_ok) & (a["pa2"] != base_ok) & (a["kv8vA"] != base_ok)).sum()) for a in R.values())
    print(f"{name} vs fp16: pa2 {p}, kv8vA {k}, shared {both} (expected if independent: {p * k / n:.2f})")
d = R["C"]["pa2"] - R["C"]["fp16"]
for a, b in ((0, 259), (259, 500)):
    print(f"pa2 vs fp16, C[{a}:{b}]: wins {int((d[a:b] > 0).sum())}, losses {int((d[a:b] < 0).sum())}")

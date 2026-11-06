#!/usr/bin/env python3
"""N5 G161 bound [calc], CPU only, on the recorded streams (queue 29 development, queue 33 former held-out):

  python3 research/n5/g161_bound.py   (from the repository root)

What a cheaper verify pass at M >= 5 rows (the MM = 8 GEMV instantiations G161 targets) can win end to end, under
the shipped per-model policies (tools/hardware_profiles/spec_policy.json): the 3B's lookdraft (the longest repeat,
else the 0.5B draft at K 3) and the 1.5B's lookup alone (-7:0, tools/spec_sim.py longest). Variants of the measured
T(M) (queue 29):
  exact5-7   rows 5..7 as cheap as a compile-time-M ("FULL") instantiation: linear from T(4) to T(8)
  m8_half    half of T(8) - T(1) removed (G161's register cap, had it been spill-free)
  m5-8_free  rows 5..8 cost T(1): the bound for any lever on the MM = 8 kernels
A19's adoption gate is >= +4% end to end."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "research/n5"))
from g157e_headroom import run  # noqa: E402
from spec_sim import simulate  # noqa: E402


def variant(tm: dict, name: str) -> dict:
    v = {int(k): x for k, x in tm["verify_ms"].items()}
    if name == "exact5-7":
        v.update({m: v[4] + (v[8] - v[4]) * (m - 4) / 4 for m in (5, 6, 7)})
    elif name == "m8_half":
        v[8] = v[1] + (v[8] - v[1]) / 2
    elif name == "m5-8_free":
        v.update({m: v[1] for m in (5, 6, 7, 8)})
    return {**tm, "verify_ms": {str(k): x for k, x in v.items()}}


def main() -> int:
    for m, policy in (("3b", "lookdraft"), ("1.5b", "-7:0")):
        tm0 = json.loads((ROOT / f"research/n5/results/q29/tm_{m}.json").read_text())
        for q in ("q29", "q33"):
            d = ROOT / "research/n5/results" / q
            streams = json.loads((d / f"streams_{m}.json").read_text())["streams"]
            dam = {x["name"]: x["argmax"] for x in json.loads((d / f"draft_tf_{m}.json").read_text())["argmax"]}
            plain = sum((len(s["out"]) - 1) * tm0["decode_ms"] for s in streams)
            r = {}
            for name in ("shipped", "exact5-7", "m8_half", "m5-8_free"):
                tm = variant(tm0, name)
                if policy == "lookdraft":
                    ms = sum(run(s["prompt"], s["out"], tm, dam[s["name"]], "lookdraft")[0] for s in streams)
                else:
                    ms = sum(simulate(s["prompt"], s["out"], tm, "longest", kmax=7, ngram=0)["ms"] for s in streams)
                r[name] = plain / ms
            print(m, policy, q, f"shipped x{r['shipped']:.3f}",
                  *(f"{k} x{x:.3f} ({(x / r['shipped'] - 1) * 100:+.1f}%)" for k, x in r.items() if k != "shipped"))
    return 0


if __name__ == "__main__":
    sys.exit(main())

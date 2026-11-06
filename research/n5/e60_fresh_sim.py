#!/usr/bin/env python3
"""N5 E60 [calc], CPU only: the simulator's speedups on a set's recorded streams, to set against that set's measured
lookup_bench rows (queue 37's fresh set: 3B -7:0 x1.258 / -7:0:3 x1.425, 1.5B x1.298 / x1.192).

  python3 research/n5/e60_fresh_sim.py RESULTS_DIR OUT.json   (RESULTS_DIR holds streams_{m}.json, draft_tf_{m}.json)

-7:0 is tools/spec_sim.py's longest repeat at adaptive K <= 7; -7:0:3 research/n5/g157e_headroom.py's lookdraft (the
C ABI's hybrid: the longest repeat, else the 0.5B draft at K 3, its measured cost). T(M): queue 29's vprof rows."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "research/n5"))
from g157e_headroom import run  # noqa: E402
from spec_sim import simulate  # noqa: E402


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        sys.exit(__doc__)
    d, out = Path(argv[0]), Path(argv[1])
    res = {}
    for m in ("3b", "1.5b"):
        tm = json.loads((ROOT / f"research/n5/results/q29/tm_{m}.json").read_text())
        streams = json.loads((d / f"streams_{m}.json").read_text())["streams"]
        dam = {x["name"]: x["argmax"] for x in json.loads((d / f"draft_tf_{m}.json").read_text())["argmax"]}
        plain = sum((len(s["out"]) - 1) * tm["decode_ms"] for s in streams)
        look = sum(simulate(s["prompt"], s["out"], tm, "longest", kmax=7, ngram=0)["ms"] for s in streams)
        hyb = sum(run(s["prompt"], s["out"], tm, dam[s["name"]], "lookdraft")[0] for s in streams)
        res[m] = {"-7:0": round(plain / look, 4), "-7:0:3": round(plain / hyb, 4)}
        print(m, res[m])
    out.write_text(json.dumps(res, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

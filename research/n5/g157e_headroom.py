#!/usr/bin/env python3
"""N5 G157d / G157e headroom [calc], CPU only, on the recorded development streams (queues 29 / 33):

  python3 research/n5/g157e_headroom.py   (from the repository root)

the C ABI's lookdraft (tools/spec_sim.py: the longest repeat at adaptive K, else the 0.5B draft at fixed K 3) against
  hindsight    the same loop choosing, each step and with hindsight, the lookup or the draft proposal by its tokens
               per ms: not implementable; it bounds what a G157e yield rule (lookup yields to the draft) can win
  adaptive_dk  the draft's K adapted as lookup's is (doubling on full acceptance, else accepted + 1, up to kmax 7):
               G157d's adaptive-K variable alone
Costs: the measured T(M) (queue 29) and the draft's measured fit (queue 30: 2.61 ms per drafted token + 2.77 ms per
draft pass)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from spec_sim import longest_draft  # noqa: E402

T_DRAFT, T_CATCH, KMAX, DK = 2.61, 2.77, 7, 3


def accepted(d: list[int], out: list[int], pos: int) -> int:
    a = 0
    while a < len(d) and d[a] == out[pos + a]:
        a += 1
    return a


def run(prompt: list[int], out: list[int], tm: dict, dam: list[int], mode: str) -> tuple[float, int]:
    """(ms, steps where the lookup proposal yielded to the draft)."""
    v = {int(k): x for k, x in tm["verify_ms"].items()}
    ctx, pos, ms, kcur, kd, yields = prompt + out[:1], 1, 0.0, min(4, KMAX), DK, 0
    while pos < len(out):
        room = len(out) - pos
        lk = longest_draft(ctx, kcur)[:max(0, room - 1)]
        dr = dam[pos:pos + min(kd, room)][:max(0, room - 1)]
        c_lookup = v[len(lk) + 1] if lk else 0.0
        c_draft = v[len(dr) + 1] + T_DRAFT * len(dr) + T_CATCH if dr else tm["decode_ms"]
        use_lookup = bool(lk)
        if mode == "hindsight" and lk:
            use_lookup = (accepted(lk, out, pos) + 1) / c_lookup >= (accepted(dr, out, pos) + 1) / c_draft
            yields += not use_lookup
        if use_lookup:
            a = accepted(lk, out, pos)
            ms += c_lookup
            kcur = min(KMAX, 2 * kcur) if a == len(lk) else max(1, a + 1)
        elif dr:
            a = accepted(dr, out, pos)
            ms += c_draft
            if mode == "adaptive_dk":
                kd = min(KMAX, 2 * kd) if a == len(dr) else max(1, a + 1)
        else:
            a = 0
            ms += tm["decode_ms"]
        ctx += out[pos:pos + a + 1]
        pos += a + 1
    return ms, yields


def main() -> int:
    for m in ("3b", "1.5b"):
        for q in ("q29", "q33"):
            d = ROOT / "research/n5/results" / q
            S = json.loads((d / f"streams_{m}.json").read_text())
            tm = json.loads((ROOT / f"research/n5/results/q29/tm_{m}.json").read_text())
            D = {x["name"]: x["argmax"] for x in json.loads((d / f"draft_tf_{m}.json").read_text())["argmax"]}
            plain = sum((len(s["out"]) - 1) * tm["decode_ms"] for s in S["streams"])
            r = {}
            for mode in ("lookdraft", "hindsight", "adaptive_dk"):
                tot = [run(s["prompt"], s["out"], tm, D[s["name"]], mode) for s in S["streams"]]
                r[mode] = (plain / sum(t[0] for t in tot), sum(t[1] for t in tot))
            print(q, m, {k: (round(x, 3), y) for k, (x, y) in r.items()},
                  f"headroom +{(r['hindsight'][0] / r['lookdraft'][0] - 1) * 100:.1f}%,"
                  f" adaptive dk {(r['adaptive_dk'][0] / r['lookdraft'][0] - 1) * 100:+.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())

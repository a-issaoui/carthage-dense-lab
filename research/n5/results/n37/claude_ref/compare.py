#!/usr/bin/env python3
"""compare.py REF.json KAT.json [KAT.json ...]: per task, the reference row against the model's rows.
Prints one line per task and the totals; reads the rows' records only (tool names and inputs per turn)."""
import json
import sys
from collections import Counter


def load(p):
    d = json.load(open(p))
    return {t["name"]: t for t in d["tasks"] if "turns" in t}


def calls(t):
    return [(u.get("name"), json.dumps(u.get("input"), sort_keys=True)) for x in t["turns"] for u in x.get("tool_uses", [])]


def shape(t):
    c = calls(t)
    n = Counter(name for name, _ in c)
    dup = sum(1 for a, b in zip(c, c[1:]) if a == b)
    out = sum((x.get("usage") or {}).get("output_tokens", 0) or x.get("output_tokens", 0) or 0 for x in t["turns"])
    return {"ok": t["success"], "to": t["timeout"], "turns": len(t["turns"]), "calls": len(c), "dup": dup,
            "wall": t["wall_s"], "out": out, "tools": dict(n)}


ref, kats = load(sys.argv[1]), [load(p) for p in sys.argv[2:]]
cls = Counter()
print(f"{'task':28} ref  kat   ref turns/calls/s   kat turns/calls/dup/s (median row)   kat tools vs ref tools")
for name, r in ref.items():
    rs = shape(r)
    ks = [shape(k[name]) for k in kats if name in k]
    if not ks:
        continue
    passes = sum(1 for k in ks if k["ok"])
    c = ("both" if rs["ok"] and passes == len(ks) else "kat only" if not rs["ok"] and passes == len(ks) else
         "neither" if not rs["ok"] and passes == 0 else "ref only" if passes == 0 else "kat unstable")
    cls[c] += 1
    m = sorted(ks, key=lambda k: k["turns"])[len(ks) // 2]
    print(f"{name:28} {'P' if rs['ok'] else 'T' if rs['to'] else 'F'}    {passes}/{len(ks)}   {rs['turns']:3}/{rs['calls']:3}/{rs['wall']:5.0f}"
          f"         {m['turns']:3}/{m['calls']:3}/{m['dup']:2}/{m['wall']:5.0f} {'TO' if any(k['to'] for k in ks) else '  '}"
          f"   {m['tools']} | {rs['tools']}   [{c}]")
print(dict(cls))
tot = lambda rows, f: sum(shape(t)[f] for t in rows.values())
print("ref totals: turns", tot(ref, "turns"), "calls", tot(ref, "calls"), "wall", round(tot(ref, "wall")), "out tokens", tot(ref, "out"))
for p, k in zip(sys.argv[2:], kats):
    k = {n: t for n, t in k.items() if n in ref}
    print(p.split("/")[-1], "totals: turns", tot(k, "turns"), "calls", tot(k, "calls"), "dup", tot(k, "dup"), "wall", round(tot(k, "wall")), "out tokens", tot(k, "out"))

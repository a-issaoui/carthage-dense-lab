#!/usr/bin/env python3
"""The stack-fix A/B read-out: per task, stage 7 r1 / r2 and the two arms (outcome, wall s, turns, the tool results
refused by the client), and the totals -> compare.json beside the arm records.
Usage: python3 research/n5/results/n37/stack/tools/compare.py"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
STAGE7 = HERE.parents[1] / "n35/stage7"
GUARDS = ("duration", "wrap", "defaults")
REFUSED = ("requires approval", "has been denied", "Newline followed by #", "brace with quote")


def rows(path: Path) -> dict[str, dict]:
    d = json.loads(path.read_text())
    out = {}
    for t in d["tasks"]:
        if "turns" not in t:
            continue
        results = [str(r.get("content")) for u in t["turns"] for r in u.get("request", {}).get("tool_results", [])]
        out[t["name"]] = {
            "outcome": "pass" if t["success"] else "timeout" if t["timeout"] else "wrong",
            "wall_s": t["wall_s"], "turns": len(t["turns"]),
            "output_tokens": sum(u.get("output_tokens") or 0 for u in t["turns"]),
            "refused": {k: sum(k in r for r in results) for k in REFUSED}}
    return out


def main() -> None:
    arms = {"stage7_r1": STAGE7 / "e2e2_native_kat_r1.json", "stage7_r2": STAGE7 / "e2e2_native_kat_r2.json",
            "armA": HERE / "e2e2_armA.json", "armB": HERE / "e2e2_armB.json"}
    data = {k: rows(p) for k, p in arms.items() if p.exists()}
    tasks = list(data.get("armA") or data.get("armB") or {})
    table = {t: {k: data[k].get(t) for k in data} for t in tasks}
    totals = {k: {"failing13_solved": sum(v[t]["outcome"] == "pass" for t in tasks if t in v and t not in GUARDS),
                  "guards_solved": sum(v[t]["outcome"] == "pass" for t in GUARDS if t in v),
                  "wall_s": round(sum(v[t]["wall_s"] for t in tasks if t in v), 1),
                  "turns": sum(v[t]["turns"] for t in tasks if t in v),
                  "output_tokens": sum(v[t]["output_tokens"] for t in tasks if t in v),
                  "refused": {r: sum(v[t]["refused"][r] for t in tasks if t in v) for r in REFUSED}}
              for k, v in data.items()}
    (HERE / "compare.json").write_text(json.dumps({"totals": totals, "tasks": table}, indent=1) + "\n")
    w = sys.stdout.write
    w("| task | " + " | ".join(data) + " |\n|---|" + "---|" * len(data) + "\n")
    for t in tasks:
        cells = [f"{c['outcome']} {c['wall_s']:.0f}/{c['turns']}" if c else "-" for c in table[t].values()]
        w(f"| {t}{' (guard)' if t in GUARDS else ''} | " + " | ".join(cells) + " |\n")
    w(json.dumps(totals, indent=1) + "\n")


if __name__ == "__main__":
    main()

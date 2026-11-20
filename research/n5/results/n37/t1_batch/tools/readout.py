"""Read-out of the batch T1. usage: readout.py REF.json RUN.json...
Per task: result, wall, turns, output tokens, the number of `->` lines written before the first edit (the checklist),
and the first turn whose request or reply differs from the reference row (prompt tokens, tool results, reply text
and calls); "identical" when none differs and the turn counts are equal."""
import hashlib
import json
import sys

EDITS = {"Edit", "MultiEdit", "NotebookEdit", "Write"}


def sig(u):
    req = u.get("request") or {}
    key = [u.get("prompt_tokens"), req.get("tool_results"), u.get("text_sha256"), u.get("tool_uses")]
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:10]


def arrows(t):
    n = 0
    for u in t["turns"]:
        n += (u.get("text") or "").count("->")
        if any(c.get("name") in EDITS for c in u.get("tool_uses") or []):
            break
    return n


ref = {t["name"]: t for t in json.load(open(sys.argv[1]))["tasks"]}
for path in sys.argv[2:]:
    d = json.load(open(path))
    print(path.rsplit("/", 1)[-1], "passed", sum(t["success"] for t in d["tasks"]), "of", len(d["tasks"]))
    for t in d["tasks"]:
        r = ref.get(t["name"])
        a, b = [sig(u) for u in t["turns"]], [sig(u) for u in r["turns"]] if r else []
        same = next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), min(len(a), len(b)))
        cmp_ = "no reference" if r is None else "identical" if a == b else f"first difference at turn {same + 1}"
        was = "" if r is None else f" (ref {'PASS' if r['success'] else 'FAIL'} {r['wall_s']:.0f}s {len(b)} turns)"
        print(f"  {t['name']:10} {'PASS' if t['success'] else 'FAIL'}{' timeout' if t.get('timeout') else '':8} "
              f"{t['wall_s']:5.0f}s {len(a):2} turns {sum(u.get('output_tokens') or 0 for u in t['turns']):5} tokens "
              f"arrows {arrows(t):2}{was} {cmp_}")

"""G695 T0: replies holding the same tool call more than once, over the recorded E2E-2 rows (held-out excluded)."""
import collections
import glob
import json

rows = [f for f in sorted(glob.glob("research/n5/results/n37/**/*.json", recursive=True))
        if "heldout" not in f and "provenance" not in f]
tot = dup = 0
by = collections.Counter()
detail = []
nrows = 0
for f in rows:
    try:
        d = json.load(open(f))
    except Exception:
        continue
    if not isinstance(d, dict) or d.get("suite") != "e2e2" or "tasks" not in d:
        continue
    nrows += 1
    for t in d["tasks"]:
        for i, u in enumerate(t.get("turns", [])):
            tu = u.get("tool_uses") or []
            if not tu:
                continue
            tot += 1
            keys = [json.dumps({"n": x.get("name"), "i": x.get("input")}, sort_keys=True) for x in tu]
            c = collections.Counter(keys)
            m = max(c.values())
            if m > 1:
                dup += 1
                by[(t["name"], bool(t["success"]))] += 1
                name = json.loads(max(c, key=c.get))["n"]
                detail.append((f.split("n37/")[1], t["name"], t["success"], i, len(tu), m, name, u.get("output_tokens"), u.get("stop_reason")))
print("rows", nrows, "replies with tool calls", tot, "with a duplicated call", dup)
for k, v in sorted(by.items()):
    print(" ", k, v)
for x in detail[:40]:
    print("  ", x)

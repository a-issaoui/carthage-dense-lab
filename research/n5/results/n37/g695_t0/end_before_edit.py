"""G695 (b) T0: where the `end` rule ended a turn in the recorded E2E-2 rows (held-out excluded), and whether an
Edit or Write had succeeded before it. A reply mixing edits with other calls counts as edited only if every result
of that reply is a success (results are not ordered: G629)."""
import collections
import glob
import json

END = "The server ended this turn"
EDIT = {"Edit", "Write", "MultiEdit"}
by = collections.Counter()
tasks = collections.defaultdict(list)
nrows = 0
for f in sorted(glob.glob("research/n5/results/n3[57]/**/*.json", recursive=True)):
    if "heldout" in f or "provenance" in f:
        continue
    try:
        d = json.load(open(f))
    except Exception:
        continue
    if not isinstance(d, dict) or d.get("suite") != "e2e2" or "tasks" not in d:
        continue
    nrows += 1
    for t in d["tasks"]:
        us = t.get("turns", [])
        edited = "no"
        for i, u in enumerate(us):
            if (u.get("text") or "").startswith(END):
                k = (edited, "pass" if t["success"] else "fail")
                by[k] += 1
                tasks[k].append(f"{f.split('results/')[1].removesuffix('.json')}:{t['name']}@{i}/{len(us)}")
                break
            names = {x.get("name") for x in u.get("tool_uses") or []}
            if names & EDIT and i + 1 < len(us):
                res = us[i + 1]["request"].get("tool_results") or []
                if names <= EDIT and any(not r["is_error"] for r in res) or res and not any(r["is_error"] for r in res):
                    edited = "yes"
                elif edited == "no":
                    edited = "unsure"
print("rows", nrows, "turns ended by the rule", sum(by.values()))
for k in sorted(by):
    print(f"edited before: {k[0]:6s} task {k[1]}: {by[k]}")
    for x in tasks[k]:
        print("   ", x)

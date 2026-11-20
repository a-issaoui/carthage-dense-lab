"""G695 (a) T0: classify the exact-duplicate tool calls inside one reply, over the recorded E2E-2 rows.

Same rows and same key as g695_t0/duplicate_calls.py (name + input, sorted keys); held-out paths are never opened.
Run from the repo root: nice -n 19 python3 -I research/n5/results/n37/g695a_t0/classify_duplicates.py
"""
import collections
import json
import os

ROOT = "research/n5/results/n37"
rows = []
for dp, dns, fns in os.walk(ROOT):
    dns[:] = sorted(x for x in dns if "heldout" not in x)
    for fn in sorted(fns):
        p = os.path.join(dp, fn)
        if fn.endswith(".json") and "heldout" not in p and "provenance" not in p:
            rows.append(p)
rows.sort()


def key(x):
    return json.dumps({"n": x.get("name"), "i": x.get("input")}, sort_keys=True)


def short(x, n=150):
    i = x.get("input")
    s = i.get("command") if isinstance(i, dict) and "command" in i else json.dumps(i, sort_keys=True)
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[:n] + "..."


nrows = tot = dup = calls = extra = 0
tools_all = collections.Counter()      # every call, by tool
tools_extra = collections.Counter()    # dropped copies, by tool
shape = collections.Counter()          # adjacent / separated by a different call
size = collections.Counter()           # (calls in the reply, copies of the duplicated call)
after_drop = collections.Counter()     # calls left in the reply after the drop
by_task = collections.Counter()
passing = []
between = collections.Counter()        # tool of the calls standing between two copies
distinct = collections.defaultdict(collections.Counter)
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
            calls += len(tu)
            for x in tu:
                tools_all[x.get("name")] += 1
            keys = [key(x) for x in tu]
            c = collections.Counter(keys)
            if max(c.values()) < 2:
                continue
            dup += 1
            by_task[(t["name"], bool(t["success"]))] += 1
            seen = {}
            kept = 0
            for j, k in enumerate(keys):
                if k in seen:
                    extra += 1
                    tools_extra[tu[j].get("name")] += 1
                    mid = tu[seen[k] + 1:j]
                    mid = [m for m in mid if key(m) != k]
                    shape["adjacent" if not mid else "separated"] += 1
                    for m in mid:
                        between[m.get("name")] += 1
                else:
                    kept += 1
                seen[k] = j
            size[(len(tu), max(c.values()))] += 1
            after_drop[kept] += 1
            for k, v in c.items():
                if v > 1:
                    x = tu[keys.index(k)]
                    distinct[(t["name"], bool(t["success"]))][x.get("name") + ": " + short(x)] += 1
                    if t["success"]:
                        passing.append((f.split("n37/")[1], t["name"], i, len(tu), v, x.get("name"), short(x, 400),
                                        [y.get("name") + ": " + short(y, 80) for y in tu]))
print("rows", nrows, "| replies with tool calls", tot, "| tool calls", calls,
      "| replies with a duplicated call", dup, "| copies a first-one-wins drop removes", extra)
print("all calls by tool:", dict(tools_all.most_common()))
print("dropped copies by tool:", dict(tools_extra.most_common()))
print("copy position vs its first occurrence:", dict(shape), "| tools standing between:", dict(between))
print("(calls in reply, copies): replies", dict(sorted(size.items())))
print("calls left after the drop: replies", dict(sorted(after_drop.items())))
print("by (task, success):", dict(sorted(by_task.items())))
print("\ndistinct duplicated calls per (task, success): count of replies")
for k in sorted(distinct):
    for s, v in distinct[k].most_common():
        print(" ", k, v, "|", s)
print("\nthe replies in passing runs:")
for p in passing:
    print(" ", p[:6])
    print("     duplicated:", p[6])
    print("     reply:", p[7])

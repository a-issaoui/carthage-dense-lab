"""G629 T0: how often the tool results of one user message arrive out of call order in the recorded E2E-2 rows
(held-out excluded). The records keep each request's tool_results as (is_error, content) with no tool_use_id and the
previous reply's tool_uses as (name, input) with no id, so a result cannot be matched to its call: the count of
messages out of call order is NOT available from them. What is counted:
  - the upper bound: user messages that answer a reply of two or more calls (only these can be out of order);
  - a lower bound: among messages of the same task that answer the same calls (the previous reply's tool_uses, equal
    as JSON) with the same multiset of results, those not in the group's most frequent order. Two orders of one
    multiset cannot both be the call order, whichever it is.
usage: python3 result_order.py [ROOT]   (ROOT: the directory holding the row records, default research/n5/results/n37)"""
import collections
import glob
import json
import sys

root = sys.argv[1] if len(sys.argv) > 1 else "research/n5/results/n37"
rows = users = multi = unpaired = 0
groups: dict = collections.defaultdict(collections.Counter)
where: dict = collections.defaultdict(list)
for f in sorted(glob.glob(root + "/**/*.json", recursive=True)):
    if "heldout" in f.lower() or "provenance" in f:
        continue
    try:
        d = json.load(open(f))
    except Exception:
        continue
    if not isinstance(d, dict) or d.get("suite") != "e2e2" or "tasks" not in d:
        continue
    rows += 1
    row = f.split("results/")[-1].removesuffix(".json")
    for t in d["tasks"]:
        us = t.get("turns", [])
        for j, u in enumerate(us):
            res = (u.get("request") or {}).get("tool_results") or []
            if not res:
                continue
            users += 1
            if len(res) < 2:
                continue
            multi += 1
            prev = us[j - 1] if j else None
            calls = (prev or {}).get("tool_uses") or []
            if not prev or len(calls) != len(res) or u["request"].get("messages") != prev["request"].get("messages", -9) + 2:
                unpaired += 1  # a side request, a rejected call or a compacted history: not grouped
                continue
            seq = tuple(json.dumps(r, sort_keys=True) for r in res)
            key = (t["name"], json.dumps(calls, sort_keys=True), tuple(sorted(seq)))
            groups[key][seq] += 1
            where[key].append(f"{row}:{t['name']}@{j} prompt_tokens={u.get('prompt_tokens')} order={list(groups[key]).index(seq)}")
print(f"rows {rows}; user messages with tool results {users}; with two or more results (upper bound) {multi}; "
      f"of those not paired with a reply of as many calls {unpaired}")
varied = {k: c for k, c in groups.items() if len(c) > 1}
single = sum(1 for c in groups.values() if sum(c.values()) == 1)
low = sum(sum(c.values()) - max(c.values()) for c in varied.values())
print(f"groups (task, same calls, same result multiset) {len(groups)}, seen once {single}, seen in more than one "
      f"order {len(varied)} holding {sum(sum(c.values()) for c in varied.values())} messages; "
      f"messages not in their group's most frequent order (lower bound) {low}")
print("tasks with a varied group:", sorted({k[0] for k in varied}))
for k in sorted(varied, key=lambda k: k[0]):
    print(f"  {k[0]}: {len(json.loads(k[1]))} calls, orders {sorted(varied[k].values(), reverse=True)}")
    for x in where[k]:
        print("     ", x)

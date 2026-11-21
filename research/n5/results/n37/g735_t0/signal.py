"""G735 T0: candidate server-side signals for "this conversation changed a file", on the recorded E2E-2 rows
(held-out excluded). The recorded tools are Bash, Edit and Read, so "a call outside the read-only and the edit
tools" is a Bash call here. A task's starting state fails its hidden tests, so a passing run changed a file: recall
is measured on the passing runs; on the failing runs a signal cannot be checked (no per-turn file hashes were kept).
  A  a successful edit-tool call (am::edited today)
  B  A, or a failed edit-tool call followed in a later reply by a call outside both sets
  C  as B, and that later call's result is not an error
The record keeps no call ids, so a call's result is known only when all results of its reply are alike.
"none" is split by whether the run holds an edit-tool call at all."""
import collections
import glob
import json

EDIT, READONLY = {"Edit", "Write", "MultiEdit"}, {"Read", "Glob", "Grep"}


def signals(turns):
    a = b = c = False
    failed = False  # a failed edit call seen in an earlier reply
    for i, u in enumerate(turns[:-1]):
        calls = u.get("tool_uses") or []
        res = turns[i + 1]["request"].get("tool_results") or []
        by_id = {r.get("id"): r["is_error"] for r in res}

        def err(call, calls=calls, res=res, by_id=by_id):  # None: not knowable
            if call.get("id") is not None and call["id"] in by_id:
                return by_id[call["id"]]
            if len(res) == len(calls) and len({r["is_error"] for r in res}) == 1:  # all alike: each call's is known
                return res[0]["is_error"]
            return None
        other = [x for x in calls if x.get("name") not in EDIT | READONLY]
        if failed and other:
            b = True
            c = c or any(err(x) is False for x in other)
        for x in calls:
            if x.get("name") in EDIT:
                e = err(x)
                a = a or e is False
                failed = failed or e is True
    return a, a or b, a or c


def main():
    by = collections.Counter()
    late = collections.defaultdict(list)
    rows = runs = 0
    for f in sorted(glob.glob("research/n5/results/n3[57]/**/*.json", recursive=True)):
        if "heldout" in f or "provenance" in f:
            continue
        try:
            d = json.load(open(f))
        except Exception:
            continue
        if not isinstance(d, dict) or d.get("suite") != "e2e2" or "tasks" not in d:
            continue
        rows += 1
        for t in d["tasks"]:
            runs += 1
            a, b, c = signals(t.get("turns", []))
            tried = any(x.get("name") in EDIT for u in t.get("turns", []) for x in u.get("tool_uses") or [])
            k = ("A" if a else "B and C" if c else "B only" if b else "none, edit call" if tried else "none, no edit call",
                 "pass" if t["success"] else "fail")
            by[k] += 1
            if k[0] != "A":
                late[k].append(f"{f.split('results/')[1].removesuffix('.json')}:{t['name']}")
    print("rows", rows, "task runs", runs)
    for k in sorted(by):
        print(f"first signal that holds: {k[0]:18s} task {k[1]}: {by[k]}")
    for k in sorted(late):
        if not k[0].startswith("none") or k[1] == "pass":
            print(k, *late[k], sep="\n    ")


if __name__ == "__main__":
    main()

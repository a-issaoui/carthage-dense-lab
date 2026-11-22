#!/usr/bin/env python3
"""G771 T0 (prediction.md): replay.py OUT.json. Reads raw_turns.jsonl under /var/tmp/carthage-e2e, held-out excluded."""
import json
import os
import sys

ENDS = ("The server ended this turn", "This turn was ended by the server")


def ok(p: str) -> bool:
    return "heldout" not in p.lower()


def turns(messages: list) -> list:
    """Per assistant tool turn: (calls, results in call order)."""
    out = []
    for i, m in enumerate(messages):
        if m["role"] != "assistant" or not isinstance(m["content"], list):
            continue
        calls = [(b["id"], b["name"], json.dumps(b["input"], sort_keys=True)) for b in m["content"] if b.get("type") == "tool_use"]
        res = {}
        for n in messages[i + 1:]:
            if n["role"] == "assistant":
                break
            if isinstance(n["content"], list):
                for b in n["content"]:
                    if b.get("type") == "tool_result":
                        c = b.get("content")
                        text = c if isinstance(c, str) else "\n".join(x.get("text", "") for x in c or [] if isinstance(x, dict))
                        res[b["tool_use_id"]] = ("Error: " if b.get("is_error") else "") + text
        out.append((tuple(c[1:] for c in calls), tuple(res.get(c[0]) for c in calls)))
    return out


def main() -> None:
    events, files = [], 0
    for d, ds, fs in os.walk("/var/tmp/carthage-e2e"):
        ds[:] = [x for x in ds if ok(x)]
        if not ok(d) or "raw_turns.jsonl" not in fs:
            continue
        files += 1
        for line in open(os.path.join(d, "raw_turns.jsonl")):
            r = json.loads(line)
            if not any(e in json.dumps(r.get("frames")) for e in ENDS):
                continue
            ts = turns(r["request"]["messages"])
            if not ts or not ts[-1][0]:
                continue
            run = 0
            for t in reversed(ts):
                if t[0] != ts[-1][0]:
                    break
                run += 1
            tail = [t[1] for t in ts[-run:]]
            same = all(x == tail[-1] for x in tail)
            a, b = (tail[-2][0] or "", tail[-1][0] or "") if run > 1 else ("", "")
            k = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            events.append({"row": os.path.relpath(d, "/var/tmp/carthage-e2e"), "task": r.get("task"), "run": run,
                           "same": same, "call": (ts[-1][0][0][0] + " " + ts[-1][0][0][1])[:160],
                           "diff": None if same else [a[max(0, k - 40):k + 60], b[max(0, k - 40):k + 60]],
                           "lens": [len(x[0] or "") for x in tail]})
    json.dump({"files": files, "ends": len(events), "same": sum(e["same"] for e in events), "events": events},
              open(sys.argv[1], "w"), indent=1)
    print(files, "files", len(events), "ends", sum(e["same"] for e in events), "same")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""G773 T0 (prediction.md): replay.py OUT.json ROOT... Reads raw_turns.jsonl under each ROOT, held-out excluded."""
import collections
import json
import os
import sys


def ok(p: str) -> bool:
    return "heldout" not in p.lower()


def result_text(b: dict) -> str:
    c = b.get("content")
    text = c if isinstance(c, str) else "\n".join(x.get("text", "") for x in c or [] if isinstance(x, dict))
    return ("Error: " if b.get("is_error") else "") + text


def main() -> None:
    out, roots = sys.argv[1], sys.argv[2:]
    files = answers = multi = 0
    by_key: collections.Counter = collections.Counter()
    by_root: collections.Counter = collections.Counter()
    examples = []
    for root in roots:
        for d, ds, fs in os.walk(root):
            ds[:] = [x for x in ds if ok(x)]
            if not ok(d) or "raw_turns.jsonl" not in fs:
                continue
            files += 1
            last: dict = {}  # task -> its longest request
            for line in open(os.path.join(d, "raw_turns.jsonl")):
                r = json.loads(line)
                req = r.get("request") or {}
                if len(req.get("messages") or []) >= len((last.get(r.get("task")) or {}).get("messages") or []):
                    last[r.get("task")] = req
            for task, req in last.items():
                required = {t["name"]: set((t.get("input_schema") or {}).get("required") or []) for t in req.get("tools") or []}
                ms = req.get("messages") or []
                for i, m in enumerate(ms):
                    if m["role"] != "assistant" or not isinstance(m["content"], list):
                        continue
                    calls = [b for b in m["content"] if b.get("type") == "tool_use"]
                    if not calls:
                        continue
                    answers += 1
                    multi += len(calls) > 1
                    res = {b["tool_use_id"]: result_text(b) for n in ms[i + 1:i + 2] if isinstance(n["content"], list)
                           for b in n["content"] if b.get("type") == "tool_result"}
                    for x in range(len(calls)):
                        for y in range(x + 1, len(calls)):
                            a, b = calls[x], calls[y]
                            if a["name"] != b["name"]:
                                continue
                            keys = sorted(k for k in set(a["input"]) | set(b["input"]) if a["input"].get(k) != b["input"].get(k))
                            if len(keys) > 1:
                                continue
                            kind = "identical" if not keys else ("required:" if keys[0] in required.get(a["name"], set()) else "optional:") + keys[0]
                            by_key[(a["name"], kind)] += 1
                            if kind.startswith("optional:"):
                                by_root[os.path.relpath(d, root).split(os.sep)[0]] += 1
                                if len(examples) < 400:
                                    ra, rb = res.get(a["id"], ""), res.get(b["id"], "")
                                    examples.append({"dir": os.path.relpath(d, root), "task": task, "tool": a["name"], "key": keys[0],
                                                     "same": {k: str(v)[:120] for k, v in a["input"].items() if k != keys[0]},
                                                     "a": str(a["input"].get(keys[0]))[:80], "b": str(b["input"].get(keys[0]))[:80],
                                                     "results_equal": ra == rb, "second_error": rb.startswith("Error") or "Exit code" in rb[:40],
                                                     "result_b": rb[:160]})
    json.dump({"files": files, "answers_with_calls": answers, "answers_with_several_calls": multi,
               "pairs": {f"{n} {k}": v for (n, k), v in sorted(by_key.items())}, "optional_pairs_by_run": dict(by_root),
               "examples": examples}, open(out, "w"), indent=1)
    print(files, answers, multi, dict(by_key))


if __name__ == "__main__":
    main()

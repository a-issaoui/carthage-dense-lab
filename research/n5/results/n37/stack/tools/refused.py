#!/usr/bin/env python3
"""The calls the client refused in a record: each turn's tool calls paired with the next turn's tool results, in order.
Usage: refused.py RECORD.json"""
import json
import sys
from collections import Counter
from pathlib import Path

KINDS = {"requires approval": "permission", "has been denied": "deny rule", "Newline followed by #": "validator #",
         "brace with quote": "validator brace"}
d = json.loads(Path(sys.argv[1]).read_text())
seen: Counter = Counter()
for t in d["tasks"]:
    turns = t.get("turns") or []
    for a, b in zip(turns, turns[1:], strict=False):
        results = b.get("request", {}).get("tool_results", [])
        for u, r in zip(a["tool_uses"], results, strict=False):
            kind = next((v for k, v in KINDS.items() if k in str(r.get("content"))), None)
            if kind:
                cmd = (u.get("input") or {}).get("command", u.get("name", ""))
                seen[(t["name"], kind, cmd.splitlines()[0][:60] if cmd else "")] += 1
for (task, kind, cmd), n in sorted(seen.items()):
    print(f"{task:10} {kind:16} x{n} {cmd}")

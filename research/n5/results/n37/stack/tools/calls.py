#!/usr/bin/env python3
"""The Bash commands of chosen tasks in a record, first ones and the version-control ones.
Usage: calls.py RECORD.json TASK[,TASK...]"""
import json
import sys
from pathlib import Path

d = json.loads(Path(sys.argv[1]).read_text())
want = set(sys.argv[2].split(","))
for t in d["tasks"]:
    if t["name"] in want and "turns" in t:
        cmds = [(u.get("input") or {}).get("command", "") for x in t["turns"] for u in x["tool_uses"]
                if u.get("name") == "Bash"]
        vcs = [c[:70] for c in cmds if c.startswith(("git ", "cd /tmp/w && git"))]
        print(t["name"], len(t["turns"]), "vcs:", vcs[:4], "first:", [c[:50] for c in cmds[:3]])

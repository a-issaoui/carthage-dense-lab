"""T0 (no GPU): before its first edit, how many of the shipped source files had a run read? Compact output only."""
import json, re, sys
EDIT = ("Edit", "Write", "MultiEdit")
def scan(path):
    o = json.load(open(path)); rows = []
    for t in o["tasks"]:
        read, first_edit, n = set(), None, 0
        for i, tu in enumerate(t["turns"]):
            for u in tu.get("tool_uses") or []:
                name, inp = u.get("name"), u.get("input") or {}
                if first_edit is None:
                    if name == "Read": read.add(str(inp.get("file_path", "")).rsplit("/", 1)[-1])
                    elif name == "Bash":
                        c = str(inp.get("command", ""))
                        if re.search(r"(^|[;&|]\s*)(sed -i|.*>\s*\S+\.py|python3? .*write)", c): first_edit = i
                        read.update(m.rsplit("/", 1)[-1] for m in re.findall(r"[\w./-]+\.\w+", c) if re.search(r"\b(cat|head|tail|sed -n|nl)\b", c))
                    elif name in EDIT: first_edit = i
        rows.append((t["name"], t["success"], len(read), first_edit, len(t["turns"])))
    return rows
for p in sys.argv[1:]:
    r = scan(p)
    def mean(xs): xs = list(xs); return round(sum(xs) / max(1, len(xs)), 2)
    ok = [x for x in r if x[1]]; bad = [x for x in r if not x[1]]
    print(p.rsplit("/", 1)[-1], "pass", len(ok), "fail", len(bad))
    print("  files read before first edit: pass", mean(x[2] for x in ok), "fail", mean(x[2] for x in bad))
    print("  first edit at turn: pass", mean(x[3] for x in ok if x[3] is not None), "fail", mean(x[3] for x in bad if x[3] is not None))
    print("  fail detail:", [(x[0], x[2], x[3], x[4]) for x in bad])

"""G684 R1, T0: the commands the Claude Code client refused in the recorded E2E-2 rows of n37 (held-out excluded;
dry runs excluded), per row, per condition (`free` = the permission bypass), per task with its outcome, and what they
cost. Read-only, CPU only: python3 -I research/n5/results/n37/r1_t0/rejections.py > .../rejections.txt

A tool result is matched to its call by position: the results of request j are the calls of reply j - 1 (the record
keeps no ids; a turn whose counts differ is counted, its command unknown). The refusal classes are
tools/t0_replay.py's (one implementation). `covered` replays the refused part against the harness's allow and deny
rules as a prefix / glob model: a model of the client's matcher, not the matcher (the real-client test of
tests/test_e2e1_harness.py is the proof)."""
import collections
import fnmatch
import glob
import importlib.util
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]


def _load(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


replay = _load("t0_replay", "tools/t0_replay.py")
e2e1 = _load("e2e1", "research/n5/results/claude_backend/e2e1/e2e1.py")
PERMISSION = ("approval", "multiple_operations")  # the allow list's classes; the others are the client's validators
RULES = [*e2e1.ALLOWED, *e2e1.git_read_rules(True), *e2e1.VARIANTS["run"]]


def text(content) -> str:
    return content if isinstance(content, str) else " ".join(b.get("text", "") for b in content if isinstance(b, dict))


def refused_parts(command: str, message: str) -> list[str]:
    """The part the client names, or the whole command. A named part ends at the first quote in the recorded rows'
    own escaping, so it is matched back to the command's parts by its head."""
    m = re.search(r"parts? requires? approval: (.*)", message, re.S)
    if not m:
        return [command.strip()]
    named = m.group(1).strip()
    parts = [p.strip() for p in re.split(r"\s*(?:&&|\|\||;|\|)\s*", command) if p.strip()]
    hit = [p for p in parts if p.startswith(named[:12]) or named.startswith(p[:12])]
    return hit or [named]


def covered(part: str, rules: list[str] = RULES, denied: list[str] = e2e1.DENIED) -> bool:
    part = re.sub(r"\s+\d?>\s*/dev/null|\s+2>&1", "", part).strip()
    if any(fnmatch.fnmatchcase(part, d[len("Bash("):-1]) for d in denied):
        return False
    prefixes = [r[len("Bash("):-len(":*)")] for r in rules if r.startswith("Bash(")]
    return any(part == p or part.startswith(p + " ") for p in prefixes)


def kind(part: str) -> str:
    w = part.split()
    if w[:1] == ["git"]:
        rest = w[3:] if w[1:2] == ["-C"] else w[1:]
        return ("git -C " if w[1:2] == ["-C"] else "git ") + " ".join(rest[:1])
    return ("echo with $?" if "$?" in part else w[0]) if w else "?"


def main() -> None:
    rows = collections.OrderedDict()
    kinds, tasks, classes, after = collections.Counter(), collections.defaultdict(collections.Counter), \
        collections.Counter(), collections.Counter()
    left = collections.Counter()
    for f in sorted(glob.glob(str(ROOT / "research/n5/results/n37/**/*.json"), recursive=True)):
        rel = f.split("results/n37/")[1]
        if "heldout" in f or "provenance" in f or "dryrun" in f:
            continue
        try:
            d = json.load(open(f))
        except Exception:
            continue
        if not isinstance(d, dict) or d.get("suite") != "e2e2" or not d.get("tasks") or "turns" not in d["tasks"][0]:
            continue
        cond = "free" if "free" in d["variant"] else "ask"
        r = rows.setdefault(rel, collections.Counter())
        r["free"] = cond == "free"
        for t in d["tasks"]:
            ts, ok = t["turns"], bool(t["success"])
            k = tasks[(t["name"], cond)]
            hit: list[set] = [set() for _ in ts]  # per reply: the permission refusals' parts it received
            n = 0
            for j in range(1, len(ts)):
                res, calls = ts[j]["request"].get("tool_results") or [], ts[j - 1].get("tool_uses") or []
                for i, tr in enumerate(res):
                    c = replay.rejection_class(text(tr.get("content")), bool(tr.get("is_error")))
                    if c:
                        classes[(c, cond)] += 1
                    if c not in PERMISSION:
                        continue
                    n += 1
                    call = calls[i] if len(calls) == len(res) else None
                    cmd = (call or {}).get("input", {}).get("command", "")
                    for p in refused_parts(cmd, text(tr["content"])) if call else ["?"]:
                        hit[j - 1].add(p)
                        kinds[kind(p)] += 1
                        left[kind(p)] += not covered(p)
                    r["resent"] += bool(call) and any(u.get("input") == call.get("input") for u in ts[j].get("tool_uses") or [])
                    r["left"] += not all(covered(p) for p in (refused_parts(cmd, text(tr["content"])) if call else ["?"]))
            turns = [i for i, h in enumerate(hit) if h]
            for i in turns:  # the reply after a refused one
                nxt = hit[i + 1] if i + 1 < len(hit) else set()
                after["refused again" if nxt else "not refused"] += 1
                after["refused again, same call"] += bool(nxt & hit[i])
            cost = (len(turns), sum(ts[i].get("output_tokens") or 0 for i in turns), sum(ts[i].get("wall_s") or 0 for i in turns))
            for c, key in ((r, ""), (k, "")):
                c["tasks" + key] += 1
                c["pass"] += ok
                c["turns"] += len(ts)
                c["rej"] += n
                c["rej_tasks"] += n > 0
                c["rej_tasks_fail"] += n > 0 and not ok
                c["rej_in_fail"] += 0 if ok else n
                c["rej_turns"] += cost[0]
                c["rej_tokens"] += cost[1]
                c["rej_wall"] += cost[2]
                c["wall"] += t.get("wall_s") or 0
                c["timeouts"] += bool(t.get("timeout"))
    print("ROWS: permission refusals (classes approval + multiple_operations), all [measured]")
    print(f"{'row':34s} cond tasks pass turns  rej in_failing tasks_with(failing) refused_turns out_tokens turn_s resent left_by_model")
    tot = collections.defaultdict(collections.Counter)
    for rel, r in rows.items():
        cond = "free" if r["free"] else "ask"
        print(f"{rel.removesuffix('.json'):34s} {cond:4s} {r['tasks']:5d} {r['pass']:4d} {r['turns']:5d} {r['rej']:4d} {r['rej_in_fail']:10d}"
              f" {r['rej_tasks']:10d}({r['rej_tasks_fail']}) {r['rej_turns']:13d} {r['rej_tokens']:10d} {r['rej_wall']:6.0f} {r['resent']:6d} {r['left']:6d}")
        tot[cond].update({x: v for x, v in r.items() if x != "free"})
        tot[cond]["rows"] += 1
    for cond, r in sorted(tot.items()):
        print(f"{'TOTAL ' + cond + ' (' + str(r['rows']) + ' rows)':34s} {cond:4s} {r['tasks']:5d} {r['pass']:4d} {r['turns']:5d} {r['rej']:4d} {r['rej_in_fail']:10d}"
              f" {r['rej_tasks']:10d}({r['rej_tasks_fail']}) {r['rej_turns']:13d} {r['rej_tokens']:10d} {r['rej_wall']:6.0f} {r['resent']:6d} {r['left']:6d}")
    print("\nEVERY CLIENT REFUSAL BY CLASS (tools/t0_replay.py's classes)")
    for (c, cond), v in sorted(classes.items(), key=lambda x: -x[1]):
        print(f"  {v:4d} {cond:4s} {c}")
    print("\nREFUSED PARTS BY FORM (permission classes; left = not covered by the harness rules as they are now, prefix model [calc])")
    for name, v in kinds.most_common():
        print(f"  {v:4d} left {left[name]:3d}  {name}")
    print(f"  total parts {sum(kinds.values())}, left {sum(left.values())}")
    print("\nTHE REPLY AFTER A REFUSED REPLY (ask rows)")
    for name, v in sorted(after.items()):
        print(f"  {v:4d} {name}")
    print("\nTASKS (ask rows; every task with a refusal, and the guards)")
    guards = ("slugify", "median", "csvreport", "ringbuffer", "base")
    for (name, cond), k in sorted(tasks.items(), key=lambda x: (-x[1]["rej"], x[0])):
        if cond == "ask" and (k["rej"] or name in guards):
            print(f"  {name:12s} runs {k['tasks']:2d} pass {k['pass']:2d} refusals {k['rej']:3d} in {k['rej_tasks']} runs ({k['rej_tasks_fail']} failing)"
                  f" refused_turns {k['rej_turns']:2d}/{k['turns']:3d} out_tokens {k['rej_tokens']:5d} turn_s {k['rej_wall']:4.0f} of {k['wall']:5.0f}"
                  f" timeouts {k['timeouts']}  | free: {tasks[(name, 'free')]['pass']}/{tasks[(name, 'free')]['tasks']}")


if __name__ == "__main__":
    main()

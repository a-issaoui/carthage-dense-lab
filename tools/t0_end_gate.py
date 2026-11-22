#!/usr/bin/env python3
"""N5 G790 end gate, tier T0: replay the server's end gate (native/end_gate.h, through the SEAM op `end_gate` of
build/anthropic_map) over the recorded Claude Code requests of development rows, CPU only.

  python3 tools/t0_end_gate.py [--bin build/anthropic_map] [--out-json T0.json] [--out-md T0.md]

Inputs (FINAL_SPEC §3.3): the reference rows (25, 26, 25 of 32: gptq/g64s_w32, t2_recovery/t2_rec, t2_rec2) and the
unit-list rows (t2_units 29, t2_units2 28). Bodies are the raw request log of each row (work/raw_turns.jsonl, whole
results), never the 300-character snippets of the run JSON. Rows given to the op: for the list rows the numbered
lines after NOTES_HEAD in the first user message (replay data, not server logic); the reference rows had no list,
so they are replayed twice: with no rows (the facts-only arm) and with the same task's unit list from
t2_units/notes (a proxy for what the server writer would give; the lists of t2_units and t2_units2 are byte-identical).

Every request of every task goes through the op (per-request arming); the task's final request (the longest, last
of that length) is the one whose answer ended the session. Limits: a C1 fire changes everything after it, so only
the first fire of a task-run is meaningful; the C2 choice is read on the request whose answer the repeat guard
replaced (its ledger equals the spare's, the repeated answer adds nothing); time left uses the task's wall_s, which
for the list rows excludes the list writing done before the session. Held-out rows are never read."""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(os.environ.get("CARTHAGE_REPO", Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(1, str(REPO / "tools"))
from t0_replay import _text, rejection_class  # noqa: E402  (shared helpers: one implementation)

N37 = REPO / "research/n5/results/n37"
WORK = Path("/var/tmp/carthage-e2e")
# name, run JSON, raw request log, kind (ref: the 25/26/25 references; list: the G790 unit-list rows)
ROWS = (("g64s_w32", N37 / "gptq/g64s_w32.json", WORK / "gptq/g64s_w32/raw_turns.jsonl", "ref"),
        ("t2_rec", N37 / "t2_recovery/t2_rec.json", WORK / "t2_recovery/t2_rec/raw_turns.jsonl", "ref"),
        ("t2_rec2", N37 / "t2_recovery/t2_rec2.json", WORK / "t2_recovery/t2_rec2/raw_turns.jsonl", "ref"),
        ("t2_units", N37 / "t2_units/t2_units.json", WORK / "t2_units/raw_turns.jsonl", "list"),
        ("t2_units2", N37 / "t2_units2/t2_units2.json", WORK / "t2_units2/raw_turns.jsonl", "list"))
NOTES = N37 / "t2_units/notes"
NOTES_HEAD = "The behaviours required, all of them:"  # RIG:2016
TARGETS = ("getpath", "grep", "movefn", "winner")
GUARD_END = "The server ended this turn"  # SRV REPEAT_END_TEXT / unedited_end_text
FIVE = ["any", "whatever", "always", "never", "every"]
CANDIDATES = FIVE + ["each", "all", "no", "none", "only", "regardless", "whichever", "no matter"]
OUT_MAX = 1200
TIMEOUT_S = 300.0  # the spec's 300 s (the rig's task timeout was 375 s, the client's 300 s)
ERROR_LINE = re.compile(r"\b[A-Z][A-Za-z]*(?:Error|Exception)\b|(?i:\b(?:error|cannot|can't|unable|unresolved|"
                        r"undefined|undeclared|not found|no such|does not exist)\b)")
ITEM = re.compile(r"^(\d+)\. (.*)$")


def rows_from_prompt(text: str) -> list:
    """The numbered lines after NOTES_HEAD (the list rows' first user message)."""
    i = text.find(NOTES_HEAD)
    if i < 0:
        return []
    out = []
    for line in text[i + len(NOTES_HEAD):].lstrip("\n").split("\n"):
        m = ITEM.match(line)
        if not m:
            break
        out.append([int(m.group(1)), m.group(2)])
    return out


def rows_from_notes(task: str) -> list:
    p = NOTES / f"{task}.txt"
    return [[int(m.group(1)), m.group(2)] for m in map(ITEM.match, p.read_text().split("\n")) if m] if p.exists() else []


def answer(frames: list) -> dict:
    """The served answer: block types, text, stop_reason; kind tool | end | guard | other."""
    types, text, stop = [], "", None
    for _, ev, d in frames:
        if ev == "content_block_start":
            types.append(d["content_block"]["type"])
        elif ev == "content_block_delta" and d["delta"].get("type") == "text_delta":
            text += d["delta"]["text"]
        elif ev == "message_delta":
            stop = d["delta"].get("stop_reason")
    kind = ("guard" if GUARD_END in text else "tool" if "tool_use" in types else
            "end" if stop == "end_turn" else "other")
    return {"kind": kind, "stop": stop}


def bash_results(body: dict) -> dict:
    """(msg, block) -> (text, is_error) of every tool_result, and the Bash call inputs by id."""
    res = {}
    for i, m in enumerate(body["messages"]):
        if m["role"] == "user" and not isinstance(m["content"], str):
            for k, b in enumerate(m["content"]):
                if b.get("type") == "tool_result":
                    res[(i, k)] = (_text(b.get("content", "")), bool(b.get("is_error")))
    return res


def bash_calls(body: dict) -> list:
    """Every answered Bash call: (result text, is_error)."""
    ids = {}
    for m in body["messages"]:
        if m["role"] == "assistant" and not isinstance(m["content"], str):
            for b in m["content"]:
                if b.get("type") == "tool_use" and b.get("name") == "Bash":
                    ids[b["id"]] = True
    out = []
    for m in body["messages"]:
        if m["role"] == "user" and not isinstance(m["content"], str):
            for b in m["content"]:
                if b.get("type") == "tool_result" and b.get("tool_use_id") in ids:
                    out.append((_text(b.get("content", "")), bool(b.get("is_error"))))
    return out


def clip(out: str, out_max: int = OUT_MAX) -> str:
    """end_gate.h clip() on characters (the bytes form differs only on non-ASCII; M5 reads lines, not bytes)."""
    if len(out.encode()) <= out_max:
        return out
    s = out.rstrip("\n")
    if len(s.encode()) <= out_max:
        return s
    ls = s.split("\n")
    if len(ls) == 1:
        return s[-out_max:]
    first = ls[0][:out_max // 2]
    room = max(0, out_max - (len(first) + 18 + len(str(len(ls)))))
    tail, used = [], 0
    for line in reversed(ls[1:]):
        need = len(line.encode()) + (1 if tail else 0)
        if used + need > room:
            break
        tail.insert(0, line)
        used += need
    if not tail:
        tail = [ls[-1][-room:] if room else ""]
    return first + f"\n[... {len(ls) - 1 - len(tail)} lines ...]\n" + "\n".join(tail)


def has_word(text: str, w: str) -> bool:
    return re.search(r"(?i)\b" + re.escape(w).replace(r"\ ", r"\s+") + r"\b", text) is not None


def run_op(binary: str, cases: list) -> tuple:
    """One batch through the SEAM; on output that is not JSON, each case alone (the bad ones are findings)."""
    def call(cs):
        p = subprocess.run([binary], input=json.dumps(cs), capture_output=True, text=True, timeout=600)
        return p.stdout, p.returncode, p.stderr
    out, rc, err = call(cases)
    try:
        return json.loads(out), []
    except json.JSONDecodeError:
        pass
    res, bad = [], []
    for k, c in enumerate(cases):
        o, rc, err = call([c])
        try:
            res.append(json.loads(o)[0])
        except (json.JSONDecodeError, IndexError):
            res.append(None)
            bad.append({"case": k, "rc": rc, "stderr": err[:200], "stdout_head": o[:200]})
    return res, bad


def replay_task(binary: str, reqs: list, rows: list) -> dict:
    cases = [{"op": "end_gate", "body": o["request"], "rows": rows, "out_max": OUT_MAX} for o in reqs]
    res, bad = run_op(binary, cases)
    per = []
    for o, r in zip(reqs, res, strict=True):
        a = answer(o["frames"])
        if r is None or "error" in r:
            per.append({"n": len(o["request"]["messages"]), "ans": a, "op": None, "err": (r or {}).get("error")})
            continue
        per.append({"n": len(o["request"]["messages"]), "ans": a, "op": r})
    final = max(range(len(reqs)), key=lambda i: (len(reqs[i]["request"]["messages"]), i))
    return {"per": per, "final": final, "bad": bad, "body": reqs[final]["request"]}


def last_epoch_texts(op: dict, results: dict) -> list:
    """(cmd, out) of the runs after last_edit."""
    return [(r["cmd"], results.get((r["msg"], r["block"]), ("", False))[0]) for r in op["runs"]
            if r["call_msg"] > op["last_edit"] >= 0]


def u_met(row: dict, cmds: list) -> str:
    """§2.6 u_criterion over a set of commands: any one command meets it."""
    lits = row["literals"]
    if not lits:
        return "na"
    for c in cmds:
        n = sum(1 for x in set(lits) if x in c)
        if n >= 2 or (n >= 1 and row["error_name"] and row["error_name"] in c):
            return "yes"
    return "no"


def choose_stop(rows: list, skip: set) -> dict | None:
    """§2.6 choose(L, stop) with no markers, rows in `skip` left out (the M10 what-if)."""
    cand = [r for r in rows if r["universal"] and r["id"] not in skip and r["status"] in ("open", "stale")]
    for r in sorted(cand, key=lambda r: r["id"]):
        if r["error_word"]:
            return r
    return min(cand, key=lambda r: r["id"]) if cand else None


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--bin", default=str(REPO / "build/anthropic_map"))
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--out-md", type=Path, required=True)
    a = ap.parse_args()
    a.bin = str(Path(a.bin).resolve())
    bsha = hashlib.sha256(Path(a.bin).read_bytes()).hexdigest()
    runs, bad_all = [], []
    for name, rj, raw, kind in ROWS:
        assert "heldout" not in str(rj) + str(raw)
        d = json.loads(rj.read_text())
        tasks = {t["name"]: t for t in d["tasks"]}
        by: dict = {}
        with open(raw) as f:
            for line in f:
                o = json.loads(line)
                by.setdefault(o["task"], []).append(o)
        arms = [("facts", "none"), ("list", "notes")] if kind == "ref" else [("list", "prompt")]
        for arm, src in arms:
            for task, reqs in by.items():
                t = tasks[task]
                if src == "none":
                    rows = []
                elif src == "notes":
                    rows = rows_from_notes(task)
                else:
                    rows = rows_from_prompt(_text(reqs[0]["request"]["messages"][0]["content"]))
                rp = replay_task(a.bin, reqs, rows)
                for b in rp["bad"]:
                    bad_all.append({"row": name, "arm": arm, "task": task, **b})
                body = rp["body"]
                fin = rp["per"][rp["final"]]
                op = fin["op"]
                results = bash_results(body)
                rec = {"row": name, "kind": kind, "arm": arm, "task": task, "pass": bool(t["success"]),
                       "timeout": bool(t.get("timeout")), "wall_s": t["wall_s"],
                       "final_turn_s": (t["turns"][-1]["wall_s"] if t.get("turns") else None),
                       "requests": len(reqs), "end": fin["ans"]["kind"], "rows_n": len(rows),
                       "op_ok": op is not None}
                if op is None:
                    runs.append(rec)
                    continue
                # C1: the session's voluntary end, after an edit
                cs = op["choice_stop"]
                rec["c1"] = (fin["ans"]["kind"] == "end" and cs["kind"] != "none")
                rec["c1_row"] = cs["row"] if rec["c1"] else 0
                rowmap = {r["id"]: r for r in op["rows"]}
                rec["c1_row_text"] = rowmap[cs["row"]]["text"][:160] if rec["c1"] else ""
                rec["c1_error_word"] = rowmap[cs["row"]]["error_word"] if rec["c1"] else None
                # C2: each request whose answer the guard replaced
                rec["guard_ends"] = []
                for i, p in enumerate(rp["per"]):
                    if p["ans"]["kind"] == "guard" and p["op"]:
                        cr = p["op"]["choice_repeat"]
                        frun = p["op"]["failing"]
                        rec["guard_ends"].append({"req": i, "pick": cr["kind"], "row": cr["row"],
                                                  "last_edit": p["op"]["last_edit"], "fact": p["op"]["fact"],
                                                  "failing": frun})
                rec["c2"] = [g["pick"] for g in rec["guard_ends"] if g["pick"] != "none"]
                # what choose(repeat) would give if the final request had been a guard end (M7 what-if)
                rec["repeat_if_final"] = op["choice_repeat"]["kind"]
                rec["last_edit"] = op["last_edit"]
                rec["fact"] = op["fact"]
                # N1 notes at the final request (they accumulate: a function of the history)
                notes = []
                for msg, blk, txt in op["fact_notes"]:
                    out = results.get((msg, blk), ("", False))[0]
                    eline = next((ln for ln in out.split("\n") if ERROR_LINE.search(ln)), "")
                    tok = re.search(r'The name "([^"]+)"', txt)
                    pth = re.search(r"\(to ([^)]*)\)", txt)
                    notes.append({"msg": msg, "block": blk, "token": tok.group(1) if tok else "",
                                  "path": pth.group(1) if pth else "", "error_line": eline.strip()[:160]})
                rec["n1"] = notes
                # failing at the final request: rejection share (M2), size and clip (M5)
                if op["failing"] is not None:
                    fr = op["runs"][op["failing"]]
                    out = results.get((fr["msg"], fr["block"]), ("", False))[0]
                    rec["failing"] = {"cmd": fr["cmd"][:120], "rejection": rejection_class(out, True),
                                      "bytes": len(out.encode())}
                # M1 and M5 over every Bash result of the final request
                bc = bash_calls(body)
                rec["m1"] = [sum(1 for o, e in bc if o.startswith("Exit code")),
                             sum(1 for o, e in bc if o.startswith("Exit code") and e)]
                big = [o for o, e in bc if e and len(o.encode()) > OUT_MAX]
                rec["m5"] = [len([o for o, e in bc if e]), len(big),
                             sum(1 for o in big if any(ERROR_LINE.search(x) for x in o.split("\n"))),
                             sum(1 for o in big if any(ERROR_LINE.search(x) for x in o.split("\n"))
                                 and any(ERROR_LINE.search(x) for x in clip(o).split("\n")))]
                # M9 and M10: the model's own last-epoch commands against the C1 row
                ep = last_epoch_texts(op, results)
                if rec["c1"]:
                    rec["m9"] = u_met(rowmap[cs["row"]], [c for c, _ in ep])
                    supp = {r["id"] for r in op["rows"]
                            if sum(1 for x in set(r["literals"]) if any(x in c or x in o for c, o in ep)) >= 2}
                    alt = choose_stop(op["rows"], supp)
                    rec["m10"] = {"suppressed": sorted(supp), "removed": cs["row"] in supp,
                                  "next": alt["id"] if alt else 0}
                # M6: per word, would a row with it fire at this end (edit made, voluntary end)?
                if arm == "list":
                    can = fin["ans"]["kind"] == "end" and op["last_edit"] >= 0
                    rec["words"] = {w: bool(can and any(has_word(r[1], w) for r in rows)) for w in CANDIDATES}
                    rec["can_c1"] = can
                    rec["rowinfo"] = [[r["id"], r["error_word"], [w for w in CANDIDATES if has_word(r["text"], w)]]
                                      for r in op["rows"]]
                runs.append(rec)
    res = {"binary": a.bin, "binary_sha256": bsha, "rows": [r[0] for r in ROWS], "bad_json": bad_all, "runs": runs}
    res["summary"] = summarize(runs)
    a.out_json.write_text(json.dumps(res, indent=1))
    a.out_md.write_text(report(res))
    print(report(res, short=True))


def pct(n, d):
    return f"{n}/{d} ({100 * n / d:.0f}%)" if d else f"{n}/0"


def summarize(runs: list) -> dict:
    ok = [r for r in runs if r["op_ok"]]
    lst = [r for r in ok if r["arm"] == "list"]
    s = {}
    m1 = [sum(r["m1"][0] for r in ok if r["arm"] != "list" or r["kind"] == "list"),
          sum(r["m1"][1] for r in ok if r["arm"] != "list" or r["kind"] == "list")]
    s["M1"] = {"exit_code_results": m1[0], "is_error": m1[1], "share": m1[1] / m1[0] if m1[0] else None,
               "pred": ">=95%", "met": bool(m1[0] and m1[1] / m1[0] >= 0.95)}
    # M2 over each task-run's failing run at its final request, and over actual C2 failed picks
    fails = [r for r in ok if r.get("failing") and (r["arm"] != "list" or r["kind"] == "list")]
    rej = sum(1 for r in fails if r["failing"]["rejection"])
    s["M2"] = {"failing_runs": len(fails), "rejections": rej, "share": rej / len(fails) if fails else None,
               "pred": "<=10%", "met": (rej / len(fails) <= 0.10) if fails else True}
    # M4, M7 on passing task-runs, per arm
    for arm in ("facts", "list"):
        p = [r for r in ok if r["arm"] == arm and r["pass"]]
        f = [r for r in ok if r["arm"] == arm and not r["pass"]]
        s[f"M4_{arm}"] = {"passing": len(p), "c1": sum(r["c1"] for r in p), "c1_share": sum(r["c1"] for r in p) / len(p),
                          "n1_runs": sum(1 for r in p if r["n1"]), "c2": sum(1 for r in p if r["c2"]),
                          "c1_on_failing": sum(r["c1"] for r in f), "failing": len(f),
                          "n1_on_failing": sum(1 for r in f if r["n1"])}
        s[f"M7_{arm}"] = {"passing": len(p), "c2_failed": sum(1 for r in p if "failed" in r["c2"]),
                          "guard_ends_on_passing": sum(1 for r in p if r["guard_ends"]),
                          "repeat_if_final_failed": sum(1 for r in p if r["repeat_if_final"] == "failed")}
    # M5
    m5 = [sum(r["m5"][k] for r in ok if r["arm"] != "list" or r["kind"] == "list") for k in range(4)]
    s["M5"] = {"failing_outputs": m5[0], "over_1200": m5[1], "over_with_error_line": m5[2], "clip_keeps": m5[3],
               "share_over": m5[1] / m5[0] if m5[0] else None, "keep_share": m5[3] / m5[2] if m5[2] else None,
               "pred": ">=95%", "met": (m5[3] / m5[2] >= 0.95) if m5[2] else True}
    # M6 over the list-arm task-runs
    w = {}
    for word in CANDIDATES:
        fp = [r for r in lst if r["pass"]]
        ff = [r for r in lst if not r["pass"]]
        rp = sum(r["words"][word] for r in fp) / len(fp)
        rf = sum(r["words"][word] for r in ff) / len(ff) if ff else 0
        w[word] = {"pass_rate": rp, "fail_rate": rf, "pass_n": sum(r["words"][word] for r in fp),
                   "fail_n": sum(r["words"][word] for r in ff)}
    keep = [x for x in CANDIDATES if (w[x]["fail_rate"] > w[x]["pass_rate"])]
    s["M6"] = {"table": w, "passing_runs": len([r for r in lst if r["pass"]]),
               "failing_runs": len([r for r in lst if not r["pass"]]), "set_by_rule": keep}
    # C1 arming share under word sets (the cancel line: >50% of passing narrows C1 to universal+error_word rows)
    def arms(r, words, narrow):
        return r["can_c1"] and any(set(ws) & set(words) and (ew or not narrow) for _, ew, ws in r["rowinfo"])
    s["C1_sets"] = {}
    for label, words in (("five", FIVE), ("rule", keep)):
        for narrow in (False, True):
            fp = [r for r in lst if r["pass"]]
            ff = [r for r in lst if not r["pass"]]
            s["C1_sets"][f"{label}{'_err' if narrow else ''}"] = {
                "words": words, "pass": sum(arms(r, words, narrow) for r in fp), "pass_n": len(fp),
                "share": sum(arms(r, words, narrow) for r in fp) / len(fp),
                "fail": sum(arms(r, words, narrow) for r in ff), "fail_n": len(ff),
                "fail_tasks": sorted({(r["task"], r["row"]) for r in ff if arms(r, words, narrow)})}
    # §3.4 guard-task candidates: pass in every reference row, not a target; most C1 + N1 fires, ties by least
    # mean time left
    refs = {r["row"] for r in ok if r["kind"] == "ref"}
    one = [r for r in ok if r["arm"] == "list"]          # one record per task-run for C1 (refs with the unit lists)
    n1src = [r for r in ok if r["arm"] == "facts" or r["kind"] == "list"]  # one per task-run for N1
    cand = []
    for task in sorted({r["task"] for r in ok}):
        if task in TARGETS:
            continue
        if not all(r["pass"] for r in ok if r["task"] == task and r["row"] in refs and r["arm"] == "facts"):
            continue
        c1 = sum(r["c1"] for r in one if r["task"] == task)
        n1 = sum(1 for r in n1src if r["task"] == task and r["n1"])
        left = [TIMEOUT_S - r["wall_s"] for r in n1src if r["task"] == task]
        cand.append({"task": task, "c1": c1, "n1": n1, "fires": c1 + n1, "mean_left_s": sum(left) / len(left),
                     "pass_all_5": all(r["pass"] for r in n1src if r["task"] == task)})
    cand.sort(key=lambda c: (-c["fires"], c["mean_left_s"]))
    s["guard_candidates"] = cand[:6]
    s["guard_pool"] = len(cand)
    # M9, M10 on passing list-arm runs with a C1 pick
    c1p = [r for r in lst if r["pass"] and r["c1"]]
    s["M9"] = {"c1_on_passing": len(c1p), "met": sum(r["m9"] == "yes" for r in c1p),
               "not": sum(r["m9"] == "no" for r in c1p), "na": sum(r["m9"] == "na" for r in c1p)}
    s["M10"] = {"c1_on_passing": len(c1p), "removed": sum(r["m10"]["removed"] for r in c1p),
                "removed_then_none": sum(r["m10"]["removed"] and not r["m10"]["next"] for r in c1p),
                "getpath": [(r["row"], r["arm"], r["m10"]["removed"]) for r in lst if r["task"] == "getpath"
                            and r["c1"]]}
    return s


def table(rows: list, cols: list) -> str:
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(str(x).replace("|", "/").replace("\n", " ") for x in r) + " |" for r in rows]
    return "\n".join(out)


def fire_row(r: dict) -> list:
    trig = []
    if r.get("c1"):
        trig.append(f"C1 U R{r['c1_row']}{' (err)' if r['c1_error_word'] else ''}")
    for g in r.get("guard_ends", []):
        trig.append(f"guard@{g['req']}: {g['pick']}" + (f" R{g['row']}" if g["row"] else "")
                    + (f" fact={g['fact']['token']}" if g.get("fact") else ""))
    n1 = ", ".join(f"{n['token']}@m{n['msg']}" for n in r.get("n1", []))
    return [r["task"], r["row"], r["arm"], "pass" if r["pass"] else "FAIL", r["end"],
            "; ".join(trig) or "-", r.get("c1_row_text", "")[:110], n1 or "-",
            (r["fact"] or {}).get("token", "-") if r.get("fact") else "-"]


def report(res: dict, short: bool = False) -> str:
    runs = [r for r in res["runs"] if r["op_ok"]]
    s = res["summary"]
    L = [f"# T0 end-gate replay\n\nSEAM binary {res['binary']} sha256 {res['binary_sha256'][:16]}; "
         f"rows {', '.join(res['rows'])}. Invalid SEAM JSON outputs: {len(res['bad_json'])}; "
         f"task-runs not replayed: {sum(not r['op_ok'] for r in res['runs'])}.\n"]
    L.append("## Fire table, targets\n")
    tg = sorted([r for r in runs if r["task"] in TARGETS], key=lambda r: (r["task"], r["arm"], r["row"]))
    L.append(table([fire_row(r) for r in tg], ["task", "run", "arm", "result", "end", "trigger: pick",
                                                "C1 row text", "N1 notes (token@msg)", "fact at final"]))
    L.append("\n## Measures\n")
    L.append("```\n" + json.dumps({k: v for k, v in s.items() if k not in ("M6", "C1_sets", "guard_candidates")},
                                     indent=1) + "\n```")
    L.append("\n### M6 per-word fire table (list arms: t2_units, t2_units2, and the references with the unit lists)\n")
    L.append(table([[w, v["pass_n"], f"{v['pass_rate']:.2f}", v["fail_n"], f"{v['fail_rate']:.2f}",
                     "join/keep" if w in s["M6"]["set_by_rule"] else "out"] for w, v in s["M6"]["table"].items()],
                   ["word", "fires on passing", "rate", "fires on failing", "rate", "rule"]))
    L.append(f"\npassing runs {s['M6']['passing_runs']}, failing runs {s['M6']['failing_runs']}")
    L.append("\n### C1 arming under word sets (list arms)\n")
    L.append(table([[k, ",".join(v["words"]), f"{v['pass']}/{v['pass_n']} ({100 * v['share']:.0f}%)",
                     f"{v['fail']}/{v['fail_n']}", " ".join(f"{t}/{r}" for t, r in v["fail_tasks"])]
                    for k, v in s["C1_sets"].items()], ["set", "words", "passing armed", "failing armed",
                                                        "failing task-runs armed"]))
    L.append("\n### Guard-task candidates (§3.4)\n")
    L.append(table([[c["task"], c["c1"], c["n1"], f"{c['mean_left_s']:.0f}", c["pass_all_5"]]
                    for c in s["guard_candidates"]], ["task", "C1 fires (5 runs)", "N1 runs (5 runs)",
                                                      "mean time left s", "passes in all 5"]))
    if short:
        return "\n".join(L)
    L.append("\n## All fires (every task-run with a C1, C2 or N1)\n")
    allf = [r for r in runs if r.get("c1") or r.get("c2") or r.get("n1") or r.get("guard_ends")]
    L.append(table([fire_row(r) for r in sorted(allf, key=lambda r: (r["task"], r["arm"], r["row"]))],
                   ["task", "run", "arm", "result", "end", "trigger: pick", "C1 row text", "N1 notes", "fact"]))
    L.append("\n## N1 notes on passing runs (for inspection)\n")
    L.append(table([[r["task"], r["row"], r["arm"], n["token"], n["path"], n["error_line"]]
                    for r in runs if r["pass"] for n in r["n1"]], ["task", "run", "arm", "token", "path", "error line"]))
    L.append("\n## M8 time left (300 s - task wall), final answer kind\n")
    seen = {}
    for r in runs:
        if r["arm"] == "facts" or r["kind"] == "list":
            seen.setdefault(r["task"], []).append(r)
    L.append(table([[t, " ".join(f"{x['row']}:{x['end']}:{TIMEOUT_S - x['wall_s']:.0f}s{'' if x['pass'] else '(F)'}"
                                 for x in v)] for t, v in sorted(seen.items())], ["task", "run:end:left"]))
    if res["bad_json"]:
        L.append("\n## Invalid SEAM output\n")
        L.append(table([[b["row"], b["arm"], b["task"], b["case"], b["rc"], b["stdout_head"][:80]]
                        for b in res["bad_json"]], ["row", "arm", "task", "case", "rc", "stdout head"]))
    return "\n".join(L)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""G790 stage 1, T1 score: per task-run of results/n37/t1_gate, the gate's markers, picks, rows, first_marker_msg,
last_edit and u_criterion from each task's FINAL request body through the SEAM op `end_gate`; the fed blocks and
whether a tool call followed, from the served answers (raw_turns frames); gate pass = passed AND >= 1 counted marker
AND last_edit > first_marker_msg; wall against the g64s reference g64s_w32 (G798). CPU only.

Rows: the server's list notes live in the prompt the server renders, not in the client's request body, so they are
not in the raw log. The rows the gate named are recovered from the marker blocks themselves ("Requirement R{k}, word
for word: "{text}""), which quote the row verbatim; they are passed as the op's `rows`."""
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from t0_end_gate import _text, answer, bash_results  # noqa: E402

REPO = Path("<repo-root>")
T1 = REPO / "research/n5/results/n37/t1_gate"
REF = REPO / "research/n5/results/n37/gptq/g64s_w32.json"
BIN = str(REPO / "build/anthropic_map")
RUNS = ((1, T1 / "run1.json", Path("/var/tmp/carthage-e2e/t1_gate_1/raw_turns.jsonl")),
        (2, T1 / "run2.json", Path("/var/tmp/carthage-e2e/t1_gate_2/raw_turns.jsonl")))
TARGETS = ("getpath", "grep", "movefn", "winner")
MARK = re.compile(r"^\[Carthage end check: (stop|repeat) (\d+)/(\d+)(?:, R(\d+))?\] ", re.M)
ROWQ = re.compile(r'Requirement R(\d+), word for word: "(.*)"$', re.M)


def served(o: dict) -> dict:
    text, tools = "", []
    for _, ev, d in o["frames"]:
        if ev == "content_block_start" and d["content_block"]["type"] == "tool_use":
            tools.append(d["content_block"]["name"])
        elif ev == "content_block_delta" and d["delta"].get("type") == "text_delta":
            text += d["delta"]["text"]
    return {"text": text, "tools": tools, "kind": answer(o["frames"])["kind"]}


def short_calls(body: dict, i_from: int) -> list:
    """Compact per-turn lines from message i_from on: assistant tool calls (name + 90 chars) and result status."""
    res = bash_results(body)
    ids = {}
    lines = []
    for i, m in enumerate(body["messages"]):
        if isinstance(m["content"], str):
            continue
        if m["role"] == "assistant":
            for b in m["content"]:
                if b.get("type") == "tool_use":
                    ids[b["id"]] = i
        if i < i_from:
            continue
        if m["role"] == "assistant":
            parts = []
            for b in m["content"]:
                if b.get("type") == "text" and b["text"].strip():
                    mk = MARK.search(b["text"])
                    parts.append(("[MARKER " + mk.group(0).strip() + "] ") if mk else
                                 "text:" + b["text"].strip().replace("\n", " ")[:70])
                elif b.get("type") == "tool_use":
                    inp = b["input"]
                    arg = inp.get("command") or inp.get("file_path") or json.dumps(inp)
                    parts.append(f"{b['name']}({str(arg).replace(chr(10), ' ')[:90]})")
            lines.append(f"m{i} A: " + " | ".join(parts))
        else:
            st = []
            for k, b in enumerate(m["content"]):
                if b.get("type") == "tool_result":
                    out, err = res[(i, k)]
                    st.append(("ERR " if err else "ok ") + out.strip().split("\n")[-1][:80])
            if st:
                lines.append(f"m{i} R: " + " || ".join(st))
    return lines


def main() -> None:
    ref = {t["name"]: t for t in json.loads(REF.read_text())["tasks"]}
    out = {"binary": BIN, "rows_source": "recovered from the marker blocks (list notes are not in client bodies)",
           "runs": []}
    narr = {}
    for n, rj, raw in RUNS:
        d = json.loads(rj.read_text())
        by: dict = {}
        for line in open(raw):
            o = json.loads(line)
            by.setdefault(o["task"], []).append(o)
        for t in d["tasks"]:
            reqs = by[t["name"]]
            fed = []
            rows = {}
            for k, o in enumerate(reqs):
                s = served(o)
                for mk in MARK.finditer(s["text"]):
                    fed.append({"req": k, "trigger": mk.group(1), "row": int(mk.group(4) or 0),
                                "then": "call" if s["tools"] else s["kind"], "tools": s["tools"]})
                for rq in ROWQ.finditer(s["text"]):
                    rows[int(rq.group(1))] = rq.group(2)
            fi = max(range(len(reqs)), key=lambda i: (len(reqs[i]["request"]["messages"]), i))
            body = reqs[fi]["request"]
            for m in body["messages"]:  # rows quoted in earlier answers kept in the history
                if m["role"] == "assistant" and not isinstance(m["content"], str):
                    for rq in ROWQ.finditer(_text(m["content"])):
                        rows[int(rq.group(1))] = rq.group(2)
            p = subprocess.run([BIN], input=json.dumps([{"op": "end_gate", "body": body,
                                                          "rows": sorted([k, v] for k, v in rows.items())}]),
                               capture_output=True, text=True)
            op = json.loads(p.stdout)[0]
            fs = served(reqs[fi])
            marks = [{"trigger": m[0], "n": m[1], "of": m[2], "row": m[3], "msg": m[4]} for m in op["markers"]]
            gp = bool(t["success"]) and len(marks) > 0 and op["last_edit"] > op["first_marker_msg"]
            rec = {"run": n, "task": t["name"], "target": t["name"] in TARGETS, "pass": bool(t["success"]),
                   "timeout": bool(t.get("timeout")), "wall_s": t["wall_s"], "ref_wall_s": ref[t["name"]]["wall_s"],
                   "ref_pass": bool(ref[t["name"]]["success"]), "requests": len(reqs),
                   "markers": marks, "first_marker_msg": op["first_marker_msg"], "last_edit": op["last_edit"],
                   "fed": fed, "u_criterion": op["u_criterion"], "gate_pass": gp,
                   "timeout_after_fire": bool(t.get("timeout")) and bool(fed),
                   "rows_recovered": {k: v[:120] for k, v in rows.items()},
                   "fact_notes_final": len(op["fact_notes"]),
                   "fact_tokens": sorted({m.group(1) for x in op["fact_notes"] if (m := re.search(r'"([^"]+)"', x[2]))}),
                   "final_answer": fs["kind"]}
            out["runs"].append(rec)
            if (t["name"] == "movefn" and n == 2) or t["name"] == "grep":
                first = min([m["msg"] for m in marks] or [max(0, len(body["messages"]) - 8)])
                narr[f"{t['name']} run{n}"] = short_calls(body, max(0, first - 4)) + [f"final answer: {fs['kind']} "
                                                                                       f"{fs['text'][:120]!r}"]
    out["narratives"] = narr
    rs = out["runs"]
    tg = [r for r in rs if r["target"]]
    gd = [r for r in rs if not r["target"]]
    fired = [r for r in rs if r["fed"]]
    s = {"gate_passes": sum(r["gate_pass"] for r in tg), "targets_n": len(tg),
         "per_target": {t: [int(r["gate_pass"]) for r in tg if r["task"] == t] for t in TARGETS},
         "raw_target_passes": {t: [int(r["pass"]) for r in tg if r["task"] == t] for t in TARGETS},
         "guards_failed_both": [t for t in {r["task"] for r in gd} if all(not r["pass"] for r in gd if r["task"] == t)],
         "guard_failures": [(r["task"], r["run"]) for r in gd if not r["pass"]],
         "guard_timeouts_after_fire": [(r["task"], r["run"]) for r in gd if r["timeout_after_fire"]],
         "feeds": sum(len(r["fed"]) for r in rs), "feeds_then_call": sum(f["then"] == "call" for r in rs for f in r["fed"]),
         "u_fires": [(r["task"], r["run"], r["u_criterion"]) for r in rs if any(f["trigger"] == "stop" for f in r["fed"])],
         "wall_all_pct": 100 * (sum(r["wall_s"] for r in rs) / sum(r["ref_wall_s"] for r in rs) - 1),
         "wall_fired_pct": 100 * (sum(r["wall_s"] for r in fired) / sum(r["ref_wall_s"] for r in fired) - 1)
         if fired else None}
    el = [u for _, _, u in s["u_fires"] if u in ("yes", "no")]
    s["u_eligible"] = len(el)
    s["u_met"] = sum(u == "yes" for u in el)
    out["summary"] = s
    print(json.dumps(s, indent=1))
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

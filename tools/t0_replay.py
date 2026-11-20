#!/usr/bin/env python3
"""N5 G677, tier T0: replay harness rules over the recorded Claude Code requests of a row (raw_turns.jsonl), CPU only.

  python3 tools/t0_replay.py RAW_TURNS.jsonl [--results ROW.json] [--repeats 3] [--max-period 5]

Per task: the client rejections by class and how many were resent unchanged (G684 R1), and where the no-progress cycle
rule would fire (G684 R2). With --results the task's outcome is printed beside it, so a fire on a passing task shows.
Limits: the last answer of a conversation has no result and is not replayed; an edit is an Edit or Write call that
succeeded (a file written through Bash is not seen); a sub-conversation of the client counts under its task's longest
request."""
import argparse
import json
from pathlib import Path

# The client's rejection wordings (Claude Code 2.1.x), a closed set read from the recorded rows (N5 G687).
REJECTIONS = (("can hide arguments from path validation", "newline_in_quotes"),
              ("contains multiple operations", "multiple_operations"),
              ("expansion obfuscation", "brace_quote"),
              ("needs approval", "redirection"),
              ("was blocked. For security, Claude Code may only", "blocked_path"),
              ("requires approval", "approval"))
KNOWN_FAILURES = ("Exit code", "<tool_use_error>")
EDIT_TOOLS = ("Edit", "Write", "MultiEdit", "NotebookEdit")


def rejection_class(text: str, is_error: bool) -> str | None:
    """The class of a client rejection, None for a result that is not one (success, exit code, tool-use error, a
    timeout or any other failure in a wording this table does not know: r1 counts those as unknown_errors)."""
    if not is_error or text.startswith(KNOWN_FAILURES):
        return None
    return next((name for needle, name in REJECTIONS if needle in text), None)


def _text(content) -> str:
    return content if isinstance(content, str) else "".join(b.get("text", "") for b in content if isinstance(b, dict))


def turns(messages: list) -> list[dict]:
    """The answered tool calls of a conversation in order: tool, key, rejected (class or None), edit_ok."""
    results: dict = {}
    for m in messages:
        if m["role"] == "user" and not isinstance(m["content"], str):
            for b in m["content"]:
                if b.get("type") == "tool_result":
                    results[b["tool_use_id"]] = (_text(b.get("content", "")), bool(b.get("is_error")))
    out = []
    for m in messages:
        if m["role"] != "assistant" or isinstance(m["content"], str):
            continue
        for b in m["content"]:
            if b.get("type") != "tool_use" or b["id"] not in results:
                continue
            text, err = results[b["id"]]
            out.append({"tool": b["name"], "key": b["name"] + " " + json.dumps(b["input"], sort_keys=True),
                        "rejected": rejection_class(text, err), "edit_ok": b["name"] in EDIT_TOOLS and not err,
                        "unknown_error": err and not text.startswith(KNOWN_FAILURES)
                        and rejection_class(text, err) is None})
    return out


def r1(ts: list[dict]) -> dict:
    """Rejections, and the calls that repeat an earlier rejected call exactly (what R1's block would stop)."""
    seen: set = set()
    classes: dict = {}
    resent = 0
    for t in ts:
        resent += t["key"] in seen
        if t["rejected"]:
            seen.add(t["key"])
            classes[t["rejected"]] = classes.get(t["rejected"], 0) + 1
    return {"rejections": sum(classes.values()), "resent": resent, "classes": classes,
            "unknown_errors": sum(t["unknown_error"] for t in ts)}


def r2(ts: list[dict], repeats: int, max_period: int) -> list[dict]:
    """Where the cycle rule fires: the last period * repeats calls repeat with that period, none of them rejected and
    no successful edit among them. One fire per loop: a turn right after a firing turn does not fire again."""
    if repeats < 2 or max_period < 1:
        raise ValueError("repeats must be at least 2 and max_period at least 1")
    fires, last = [], -2
    for i in range(len(ts)):
        for p in range(1, max_period + 1):
            n = p * repeats
            if i + 1 < n:
                break
            win = ts[i + 1 - n:i + 1]
            if any(t["rejected"] or t["edit_ok"] for t in win) or any(win[j]["key"] != win[j - p]["key"]
                                                                       for j in range(p, n)):
                continue
            if i != last + 1:
                fires.append({"turn": i, "period": p, "edited": any(t["edit_ok"] for t in ts[:i + 1 - n])})
            last = i
            break
    return fires


def load(raw: Path) -> dict[str, list]:
    """Each task's longest request (the conversation as the client last sent it)."""
    convs: dict = {}
    with open(raw) as f:
        for line in f:
            o = json.loads(line)
            msgs = o["request"]["messages"]
            if len(msgs) >= len(convs.get(o["task"], [])):
                convs[o["task"]] = msgs
    return convs


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("raw", type=Path)
    ap.add_argument("--results", type=Path)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--max-period", type=int, default=5)
    a = ap.parse_args()
    ok = {}
    if a.results:
        ok = {t["name"]: bool(t["success"]) for t in json.loads(a.results.read_text())["tasks"]}
    tot = {"rejections": 0, "resent": 0, "unknown_errors": 0, "fires": 0, "fires_on_pass": 0, "fires_unedited": 0}
    for task, msgs in load(a.raw).items():
        ts = turns(msgs)
        a1, a2 = r1(ts), r2(ts, a.repeats, a.max_period)
        tot["rejections"] += a1["rejections"]
        tot["resent"] += a1["resent"]
        tot["unknown_errors"] += a1["unknown_errors"]
        tot["fires"] += len(a2)
        tot["fires_on_pass"] += len(a2) if ok.get(task) else 0
        tot["fires_unedited"] += sum(not f["edited"] for f in a2)
        print(f"{task:12s} {'pass' if ok.get(task) else 'fail' if task in ok else '-':4s} turns {len(ts):3d} "
              f"rejected {a1['rejections']:2d} resent {a1['resent']:2d} fires "
              + " ".join(f"t{f['turn']}/p{f['period']}{'e' if f['edited'] else ''}" for f in a2))
    print(json.dumps(tot))


if __name__ == "__main__":
    main()

"""G532 breaker read-out: per task and arm, the outcome, wall time, turns, repeats, ends and nudges, and the reuse;
against stage 7's two native rows. Usage, from the repository root:
    python3 analyse.py OUT_JSON WORK_ROOT     (WORK_ROOT: the arms' work dirs, WORK_ROOT/ARM/raw_turns.jsonl)

Per task the events are attributed from the client-side transcript (raw_turns.jsonl, one record per request in order):
- repeat: the answer (its text and tool calls, tool_use ids dropped) equals the same task's previous answer (the
  client-side view; the totals are checked against the server's counters);
- ended: the answer's last block is the server's end-of-turn notice (--repeat-turn end; the text an ended answer
  had before its tool calls stays in front of it);
- nudged: in the nudge arm only (the mode on the server's startup line; no other mode appends the reminder), the
  request's last 2 assistant tool turns are the same calls with the same results (a port of am::repeat_run on
  strings; --repeat-turn-after 2).
The arm totals are the server's own counters, from the last /metrics sample of stage 7's poller (metrics_ARM.jsonl)."""
import json
import sys
from pathlib import Path

B = Path("research/n5/results/n35/breaker")
S7 = Path("research/n5/results/n35/stage7")
ARMS = ("count", "end", "nudge")
# the notice as this row's arms were served it (the committed transcripts hold it), then the server's current one
END_TEXTS = ("The server ended this turn: the answer repeated the previous answer token for token.",
             "The server ended this turn: the answer repeated the conversation's previous answer.")
CTR = ("repeat_turn_total", "repeat_turn_ended_total", "repeat_nudge_total", "prompt_reused_tokens_total",
       "snapshot_restores_total", "snapshot_taken_total", "reuse_miss_total")


def category(t: dict) -> str:
    if "turns" not in t:
        return "skipped"
    if t["success"]:
        return "pass"
    if any(u.get("http_status") != 200 for u in t["turns"]):
        return "infrastructure"
    return "timeout" if t["timeout"] else "wrong answer"


def answer(frames: list) -> tuple:
    """The served answer from its SSE frames: (text, ((name, input JSON), ...)), tool_use ids dropped."""
    text, calls, cur = "", [], None
    for _, name, d in frames:
        if name == "content_block_start" and d["content_block"]["type"] == "tool_use":
            cur = [d["content_block"]["name"], ""]
        elif name == "content_block_delta":
            dl = d["delta"]
            if dl["type"] == "text_delta":
                text += dl["text"]
            elif dl["type"] == "input_json_delta" and cur is not None:
                cur[1] += dl["partial_json"]
        elif name == "content_block_stop" and cur is not None:
            calls.append(tuple(cur))
            cur = None
    return text, tuple(calls)


def ended(frames: list) -> bool:
    """The answer ends with the notice: its last content block is a text block that is the notice, whole (Codex round
    6: an ended repeat keeps its leading prose, so the answer is prose + notice, never the notice alone)."""
    blocks: list = []
    for _, name, d in frames:
        if name == "content_block_start":
            blocks.append([d["content_block"]["type"], ""])
        elif name == "content_block_delta" and d["delta"]["type"] == "text_delta" and blocks:
            blocks[-1][1] += d["delta"]["text"]
    return bool(blocks) and blocks[-1][0] == "text" and blocks[-1][1] in END_TEXTS


def text_of(c) -> str:
    if isinstance(c, str):
        return c
    return "\n".join(b.get("text", "") for b in c or [] if isinstance(b, dict))


def repeat_run(messages: list) -> int:
    """am::repeat_run on strings: the trailing run of identical tool turns (calls, results paired by tool_use_id)."""
    turns = []
    for i, m in enumerate(messages):
        if m["role"] != "assistant" or not isinstance(m["content"], list):
            continue
        calls = [b for b in m["content"] if b.get("type") == "tool_use"]
        res = {}
        for u in messages[i + 1:]:
            if u["role"] == "assistant":
                break
            for b in u["content"] if isinstance(u["content"], list) else []:
                if b.get("type") == "tool_result":
                    out = text_of(b.get("content"))
                    res[b["tool_use_id"]] = "Error: " + out if b.get("is_error") else out
        key = tuple((c["name"], json.dumps(c["input"], separators=(",", ":")), res.get(c["id"])) for c in calls)
        turns.append(key if calls and all(k[2] is not None for k in key) else None)
    if not turns or turns[-1] is None:
        return 0
    n = 0
    for t in reversed(turns):
        if t != turns[-1]:
            break
        n += 1
    return n


def events(raw: Path, mode: str | None = None) -> dict:
    """mode: the arm's --repeat-turn as its startup line gives it ('count', 'end', 'nudge:2', ...)."""
    nudges = (mode or "").split(":")[0] == "nudge"  # Codex round 7: count showed nudges its server never made
    out: dict = {}
    prev: dict = {}  # per task: an answer repeats the previous answer of its own conversation (Codex round 4, #4)
    for line in open(raw):
        r = json.loads(line)
        e = out.setdefault(r["task"], {"requests": 0, "repeats": 0, "ended": 0, "nudged": 0})
        e["requests"] += 1
        a = answer(r.get("frames") or [])
        if ended(r.get("frames") or []):  # served in place of a repeated answer (the model's calls are not visible here)
            e["ended"] += 1
            e["repeats"] += 1
        elif r["task"] in prev and a == prev[r["task"]]:
            e["repeats"] += 1
        if nudges and repeat_run(r["request"]["messages"]) >= 2:
            e["nudged"] += 1
        prev[r["task"]] = a
    return out


def row(rec_path: Path, raw: Path | None, metrics_path: Path | None) -> dict:
    d = json.load(open(rec_path))
    ev = events(raw, (d.get("server_startup") or {}).get("repeat_turn")) if raw and raw.exists() else {}
    tasks = {}
    for t in d["tasks"]:
        turns = t.get("turns", [])
        prompt = sum(u.get("prompt_tokens") or 0 for u in turns)
        reused = sum(u.get("reused_metric_delta") or 0 for u in turns)
        tasks[t["name"]] = {"outcome": category(t), "why": t.get("why"), "wall_s": t.get("wall_s"), "turns": len(turns),
                            "prompt_tokens": prompt, "reused_tokens": reused,
                            "reused_share": round(reused / prompt, 3) if prompt else None, **ev.get(t["name"], {})}
    last = {}
    if metrics_path and metrics_path.exists():
        samples = [s for s in map(json.loads, open(metrics_path)) if "m" in s]
        last = samples[-1]["m"] if samples else {}
    s = d["score"]
    prompt = sum(t["prompt_tokens"] for t in tasks.values())
    reused = sum(t["reused_tokens"] for t in tasks.values())
    return {"passed": s["passed"], "wall_s": s["wall_s"], "turns": s["turns"], "timeouts": s["timeouts"],
            "repeat_turn": (d.get("server_startup") or {}).get("repeat_turn"), "peak_vram_mib": d.get("peak_vram_mib"),
            "server_counters_final": {k: last.get("carthage_" + k) for k in CTR},
            "reused_share": round(reused / prompt, 3) if prompt else None, "tasks": tasks}


def main() -> None:
    work = Path(sys.argv[2])
    res = {"arms": {a: row(B / f"e2e2_{a}.json", work / a / "raw_turns.jsonl", B / f"metrics_{a}.jsonl")
                    for a in ARMS if (B / f"e2e2_{a}.json").exists()}}
    names = list(next(iter(res["arms"].values()))["tasks"]) if res["arms"] else []
    res["stage7"] = {}
    for r in ("r1", "r2"):
        st = row(S7 / f"e2e2_native_kat_{r}.json", None, None)["tasks"]
        res["stage7"][r] = {n: {k: st[n][k] for k in ("outcome", "wall_s", "turns")} for n in names}
    json.dump(res, open(sys.argv[1], "w"), indent=1)
    print("task".ljust(11), *(f"{a:>34}" for a in res["arms"]))
    for n in names:
        cells = []
        for a in res["arms"]:
            t = res["arms"][a]["tasks"][n]
            cells.append(f"{t['outcome'][:7]:>8} {t['wall_s']:>6} s {t['turns']:>3} t r{t.get('repeats', 0):>2}"
                         f" e{t.get('ended', 0)} n{t.get('nudged', 0):>2}")
        print(n.ljust(11), *(f"{x:>34}" for x in cells))
    for a, r in res["arms"].items():
        c = r["server_counters_final"]
        print(a, "passed", r["passed"], "wall", r["wall_s"], "turns", r["turns"], "server", r["repeat_turn"],
              "| server counters: repeat", c["repeat_turn_total"], "ended", c["repeat_turn_ended_total"], "nudged",
              c["repeat_nudge_total"], "| reused share", r["reused_share"])


if __name__ == "__main__":
    main()

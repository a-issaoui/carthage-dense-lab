#!/usr/bin/env python3
"""N5 G692: where a task row's time goes, from the row's own record (no rerun, CPU only).

  python3 tools/row_timeline.py ROW.json [--slowest 10]

Per task and for the row: time to the first token (prompt processing), decode (output tokens / decode tok/s), other
server time (the rest of each request's wall: stream end, cache work outside the first token), and client time (the
task's wall minus its requests: the client itself, its tools, the hidden tests are not in it). Then the slowest
requests. A request without its numbers (cut by a timeout) counts whole as other server time and is counted.
The residuals are printed as they come out: a negative other or client time means the record's own times disagree
(a task killed at its time limit, G692), and is left visible instead of clamped."""
import argparse
import json
from pathlib import Path

PARTS = ("first_token_s", "decode_s", "server_other_s", "client_s")


def split(task: dict) -> dict:
    """One task's wall time in the four parts, plus its turns, tokens and requests without numbers."""
    first = decode = server = 0.0
    tokens = incomplete = 0
    for u in task["turns"]:
        wall, ttft, out, rate = (u.get(k) for k in ("wall_s", "ttft_server_s", "output_tokens", "decode_tok_s"))
        server += wall or 0.0
        tokens += out or 0
        if wall is None or ttft is None or ttft < 0 or out is None or (out and not (rate and rate > 0)):
            incomplete += 1
            continue
        first += ttft
        decode += out / rate if out else 0.0
    return {"task": task["name"], "ok": bool(task.get("success")), "timeout": bool(task.get("timeout")),
            "wall_s": task["wall_s"], "turns": len(task["turns"]), "output_tokens": tokens,
            "first_token_s": first, "decode_s": decode, "server_other_s": server - first - decode,
            "client_s": task["wall_s"] - server, "incomplete_turns": incomplete}


def slowest(tasks: list[dict], n: int) -> list[dict]:
    """The n requests with the longest wall, longest first; a request without a wall is left out."""
    rows = [{"task": t["name"], "turn": i, "wall_s": u.get("wall_s") or 0.0, "ttft_server_s": u.get("ttft_server_s"),
             "prompt_tokens": u.get("prompt_tokens"), "output_tokens": u.get("output_tokens"),
             "decode_tok_s": u.get("decode_tok_s")} for t in tasks for i, u in enumerate(t["turns"]) if u.get("wall_s") is not None]
    return sorted(rows, key=lambda r: -r["wall_s"])[:n]


def total(splits: list[dict]) -> dict:
    """The row: each numeric field summed over the tasks."""
    keys = ("wall_s", "turns", "output_tokens", *PARTS, "incomplete_turns")
    return {k: sum(s[k] for s in splits) for k in keys}


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("row", type=Path)
    ap.add_argument("--slowest", type=int, default=10)
    a = ap.parse_args()
    if a.slowest < 0:
        ap.error("--slowest takes a count of 0 or more")
    tasks = json.loads(a.row.read_text())["tasks"]
    splits = [split(t) for t in tasks]
    print(f"{'task':12s} {'':4s} {'wall':>6s} {'turns':>5s} {'tokens':>6s} {'first':>6s} {'decode':>6s} {'other':>6s} "
          f"{'client':>6s}")
    for s in splits:
        state = "pass" if s["ok"] else "time" if s["timeout"] else "fail"
        print(f"{s['task']:12s} {state:4s} {s['wall_s']:6.0f} {s['turns']:5d} {s['output_tokens']:6d} "
              + " ".join(f"{s[k]:6.0f}" for k in PARTS))
    tot = total(splits)
    print(f"{'row':12s} {'':4s} {tot['wall_s']:6.0f} {tot['turns']:5d} {tot['output_tokens']:6d} "
          + " ".join(f"{tot[k]:6.0f}" for k in PARTS))
    if tot["wall_s"]:
        print("share        " + " ".join(f"{k[:-2]} {100 * tot[k] / tot['wall_s']:.1f}%" for k in PARTS))
    print(f"requests without numbers {tot['incomplete_turns']}")
    for r in slowest(tasks, a.slowest):
        print(f"slow {r['task']:12s} turn {r['turn']:3d} wall {r['wall_s']:6.1f} first {r['ttft_server_s']} "
              f"prompt {r['prompt_tokens']} out {r['output_tokens']} tok/s {r['decode_tok_s']}")


if __name__ == "__main__":
    main()

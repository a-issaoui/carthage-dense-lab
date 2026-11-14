#!/usr/bin/env python3
"""A scripted POST /v1/messages agent loop against a running carthage-server (FIXES G342, G271's measurement).

    python3 tools/messages_loop.py --url http://127.0.0.1:PORT --key-file KEY --script SCRIPT.json --out OUT.json
    python3 tools/messages_loop.py compare OFF.json ARM.json [ARM.json ...]

The script (JSON):
    {"base": {...},                  a /v1/messages body without its messages (system, tools, model, max_tokens)
     "max_turns": 4,                 per task
     "gaps_ms": [50, 2000],          the wait before turn t of a task (t >= 2), cycled
     "tool_results": {"Read": ["..."], "*": ["ok"]},   canned results per tool name, cycled per task
     "cost_model": [c0_s, a_ms, b_us],                  optional: TTFT = c0 + a (n - k) + b (n^2 - k^2), per turn
     "tasks": [{"name": "list", "user": ["first user text", "a follow-up when the model calls no tool"],
                "tool_results": {...}}]}   optional: this task's own canned results (else the script's)

Each task is its own conversation (as one `claude -p` run). A turn sends the history with "stream": true; the answer's
blocks go back as the assistant turn, followed by one tool_result per tool_use (canned) or the task's next user text;
the task ends at max_turns or when neither exists. Decoding is exact greedy and the script is fixed, so two servers
that are byte-identical give the same transcript: `compare` checks the answers' sha256 turn by turn and reports the
first difference, then the TTFT totals.

Per turn [measured]: client TTFT (the request -> message_start, which the server sends with the first token), the
server's TTFT (the /metrics carthage_ttft_seconds_sum delta), n = input_tokens + cache_read_input_tokens, k =
cache_read_input_tokens, output tokens, the wall time, and the cost model's TTFT for that (n, k) [calc].
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import sys
import time
import urllib.parse
from pathlib import Path
from typing import Any

FORMAT = "carthage-messages-loop/1"


def predicted_ttft(model: list[float] | None, n: int, k: int) -> float | None:
    """The plan's cost model: c0 [s] + a [ms] per prefilled row + b [us] x (n^2 - k^2) for the rows' positions."""
    if not model:
        return None
    c0, a, b = model
    return c0 + a * 1e-3 * (n - k) + b * 1e-6 * (n * n - k * k)


def parse_sse(lines: Any, clock: Any = time.monotonic) -> tuple[list[dict[str, Any]], float | None]:
    """Anthropic stream lines -> (the data objects in order, the arrival time of message_start)."""
    events: list[dict[str, Any]] = []
    t_start = None
    for raw in lines:
        line = raw.decode() if isinstance(raw, bytes) else raw
        if not line.startswith("data:"):
            continue
        d = json.loads(line[5:])
        if d.get("type") == "message_start" and t_start is None:
            t_start = clock()
        events.append(d)
    return events, t_start


def assemble(events: list[dict[str, Any]]) -> dict[str, Any]:
    """The assistant turn the stream describes: content blocks (text, tool_use with its parsed input), stop_reason
    and the usage of message_start (the prompt's split) and message_delta (the output)."""
    blocks: dict[int, dict[str, Any]] = {}
    partial: dict[int, str] = {}
    out: dict[str, Any] = {"stop_reason": None, "usage": {}, "errors": []}
    for d in events:
        t = d.get("type")
        if t == "message_start":
            out["usage"].update(d["message"].get("usage", {}))
        elif t == "content_block_start":
            b = dict(d["content_block"])
            blocks[d["index"]] = b
            partial[d["index"]] = ""
        elif t == "content_block_delta":
            x = d["delta"]
            if x["type"] == "text_delta":
                blocks[d["index"]]["text"] = blocks[d["index"]].get("text", "") + x["text"]
            elif x["type"] == "input_json_delta":
                partial[d["index"]] += x["partial_json"]
        elif t == "message_delta":
            out["stop_reason"] = d["delta"].get("stop_reason")
            out["usage"].update(d.get("usage", {}))
        elif t == "error":
            out["errors"].append(d.get("error"))
    content = []
    for i in sorted(blocks):
        b = blocks[i]
        if b["type"] == "tool_use":
            b["input"] = json.loads(partial[i]) if partial[i] else b.get("input", {})
        if b["type"] in ("text", "tool_use"):
            content.append(b)
    out["content"] = content
    return out


def reply_to(content: list[dict[str, Any]], results: dict[str, list[str]], used: dict[str, int],
             user_texts: list[str]) -> dict[str, Any] | None:
    """The user turn that follows an answer: one canned tool_result per tool_use (cycled per tool name), else the
    task's next scripted text, else None (the task is over)."""
    uses = [b for b in content if b["type"] == "tool_use"]
    if uses:
        out = []
        for u in uses:
            pool = results.get(u["name"]) or results.get("*") or ["ok"]
            i = used.get(u["name"], 0)
            used[u["name"]] = i + 1
            out.append({"type": "tool_result", "tool_use_id": u["id"], "content": pool[i % len(pool)], "is_error": False})
        return {"role": "user", "content": out}
    if user_texts:
        return {"role": "user", "content": user_texts.pop(0)}
    return None


def answer_hash(content: list[dict[str, Any]], stop_reason: str | None = None, output_tokens: int = 0) -> str:
    """sha256 of what the model produced: text and tool calls (name + input) in block order, the stop reason and the
    output token count (G271 review #1); the server's random tool ids are not the model's output."""
    canon = [{"text": b["text"]} if b["type"] == "text" else {"name": b["name"], "input": b["input"]} for b in content]
    canon.append({"stop": stop_reason, "tokens": output_tokens})
    return hashlib.sha256(json.dumps(canon, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class Client:
    def __init__(self, url: str, key: str) -> None:
        u = urllib.parse.urlsplit(url)
        if u.hostname not in ("127.0.0.1", "localhost", "::1"):
            raise SystemExit("messages_loop: loopback servers only")
        self.host, self.port, self.key = u.hostname, u.port or 80, key

    def _conn(self) -> http.client.HTTPConnection:
        return http.client.HTTPConnection(self.host, self.port, timeout=1800)

    def metric(self, name: str) -> float:
        c = self._conn()
        c.request("GET", "/metrics", headers={"Authorization": f"Bearer {self.key}"})
        text = c.getresponse().read().decode()
        c.close()
        return sum(float(ln.split()[-1]) for ln in text.splitlines() if ln.startswith(name))

    def turn(self, body: dict[str, Any]) -> dict[str, Any]:
        m0 = self.metric("carthage_ttft_seconds_sum")
        c = self._conn()
        t0 = time.monotonic()
        c.request("POST", "/v1/messages?beta=true", body=json.dumps(body).encode(),
                  headers={"x-api-key": self.key, "content-type": "application/json", "anthropic-version": "2023-06-01"})
        r = c.getresponse()
        if r.status != 200:
            raise SystemExit(f"messages_loop: HTTP {r.status}: {r.read()[:300]!r}")
        events, t_start = parse_sse(r)
        t1 = time.monotonic()
        c.close()
        a = assemble(events)
        a["ttft_client_s"] = None if t_start is None else round(t_start - t0, 4)
        a["ttft_server_s"] = round(self.metric("carthage_ttft_seconds_sum") - m0, 4)
        a["wall_s"] = round(t1 - t0, 4)
        return a


def run(client: Any, script: dict[str, Any], sleep: Any = time.sleep) -> dict[str, Any]:
    base = {**script["base"], "stream": True}
    gaps = script.get("gaps_ms") or [0]
    model = script.get("cost_model")
    turns = []
    for task in script["tasks"]:
        texts = list(task["user"])
        msgs: list[dict[str, Any]] = [{"role": "user", "content": texts.pop(0)}]
        used: dict[str, int] = {}
        for t in range(script.get("max_turns", 4)):
            gap = gaps[(t - 1) % len(gaps)] if t else 0
            if gap:
                sleep(gap / 1000)
            a = client.turn({**base, "messages": msgs})
            if a["errors"]:
                raise SystemExit(f"messages_loop: stream error in {task['name']} turn {t + 1}: {a['errors']}")
            u = a["usage"]
            k = int(u.get("cache_read_input_tokens", 0))
            n = int(u.get("input_tokens", 0)) + k
            p = predicted_ttft(model, n, k)
            turns.append({"task": task["name"], "turn": t + 1, "gap_ms": gap, "n": n, "k": k,
                          "output_tokens": int(u.get("output_tokens", 0)), "stop_reason": a["stop_reason"],
                          "tools": [b["name"] for b in a["content"] if b["type"] == "tool_use"],
                          "sha256": answer_hash(a["content"], a["stop_reason"], int(u.get("output_tokens", 0))), "ttft_client_s": a["ttft_client_s"],
                          "ttft_server_s": a["ttft_server_s"], "wall_s": a["wall_s"],
                          "ttft_predicted_s": None if p is None else round(p, 4)})
            nxt = reply_to(a["content"], task.get("tool_results", script.get("tool_results", {})), used, texts)
            if nxt is None:
                break
            msgs = msgs + [{"role": "assistant", "content": a["content"]}, nxt]
    return {"format": FORMAT, "turns": turns,
            "total_ttft_client_s": round(sum(t["ttft_client_s"] or 0 for t in turns), 4),
            "total_ttft_server_s": round(sum(t["ttft_server_s"] for t in turns), 4),
            "total_wall_s": round(sum(t["wall_s"] + t["gap_ms"] / 1000 for t in turns), 4)}


def ratio(a: float, b: float) -> float | None:
    return round(a / b, 4) if b > 0 else None


def compare(ref: dict[str, Any], arms: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Exactness and totals of each arm against the reference run (reuse off)."""
    out: dict[str, Any] = {"exact": True, "arms": {}}
    for name, arm in arms.items():
        diff = None
        for i, (a, b) in enumerate(zip(ref["turns"], arm["turns"], strict=False)):
            if (a["task"], a["turn"], a["n"], a["sha256"]) != (b["task"], b["turn"], b["n"], b["sha256"]):
                diff = {"index": i, "task": b["task"], "turn": b["turn"]}
                break
        if diff is None and len(ref["turns"]) != len(arm["turns"]):
            diff = {"index": min(len(ref["turns"]), len(arm["turns"])), "task": None, "turn": None}
        out["arms"][name] = {
            "first_difference": diff,
            "ttft_ratio": ratio(arm["total_ttft_server_s"], ref["total_ttft_server_s"]),
            "wall_ratio": ratio(arm["total_wall_s"], ref["total_wall_s"]),
            "reused_rows": sum(t["k"] for t in arm["turns"]), "prompt_rows": sum(t["n"] for t in arm["turns"])}
        out["exact"] = out["exact"] and diff is None
    return out


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "compare":
        if len(argv) < 3:
            print("usage: messages_loop.py compare OFF.json ARM.json [ARM.json ...]", file=sys.stderr)
            return 2
        ref = json.loads(Path(argv[1]).read_text())
        res = compare(ref, {Path(p).stem: json.loads(Path(p).read_text()) for p in argv[2:]})
        print(json.dumps(res, indent=1))
        return 0 if res["exact"] else 1
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", required=True)
    ap.add_argument("--key-file", required=True)
    ap.add_argument("--script", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    res = run(Client(a.url, Path(a.key_file).read_text().strip()), json.loads(Path(a.script).read_text()))
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(f"{len(res['turns'])} turns, TTFT total {res['total_ttft_server_s']} s (server), wall {res['total_wall_s']} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""One task's turns from a work directory's raw_turns.jsonl: per turn the response text and tool calls rebuilt from
the SSE frames (cut), the stop reason, the output tokens and the turn's seconds. Usage: turns.py RAW_TURNS.jsonl TASK [CHARS]"""
import json
import sys
from pathlib import Path

cut = int(sys.argv[3]) if len(sys.argv) > 3 else 300
n = 0
for line in Path(sys.argv[1]).read_text().splitlines():
    d = json.loads(line)
    if d.get("task") != sys.argv[2]:
        continue
    text, tools, stop, out, last = "", [], None, None, 0.0
    for t, ev, data in d.get("frames") or []:
        last = t
        if ev == "content_block_start" and data["content_block"].get("type") == "tool_use":
            tools.append([data["content_block"]["name"], ""])
        elif ev == "content_block_delta":
            dl = data["delta"]
            if dl.get("type") == "text_delta":
                text += dl["text"]
            elif dl.get("type") == "input_json_delta" and tools:
                tools[-1][1] += dl["partial_json"]
        elif ev == "message_delta":
            stop, out = data["delta"].get("stop_reason"), (data.get("usage") or {}).get("output_tokens")
    print(f"--- turn {n}: {last:.0f} s, stop {stop}, output {out}")
    n += 1
    if text:
        print("  text:", text[:cut].replace("\n", " | "))
    for name, args in tools:
        print(f"  {name}:", args[:cut].replace("\\n", " | "))

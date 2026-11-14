#!/usr/bin/env python3
"""G271's script S1 (plans/2026-11-13_g271_prefix_reuse_default.md): Claude Code's bare request (system + Bash / Edit /
Read) driving 3 tasks of up to 4 turns, canned tool results of ~40, ~250 and ~3,000 tokens, gaps of 50 ms and 2 s.
Writes research/n5/results/g271/s1.json (tools/messages_loop.py's script)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).with_name("s1.json")
SRC = (ROOT / "tools/messages_loop.py").read_text()[:9000]  # a ~3k-token source file, public repo code
LS = "calc.py\nnotes.txt\nREADME.md\ntest_calc.py"
TESTS = "\n".join(f"test_calc.py::test_case_{i} PASSED" for i in range(12)) + "\n\n12 passed in 0.04s"
COST_7B = [0.32, 2.37, 0.432]  # TTFT = c0 [s] + a [ms] (n - k) + b [us] (n^2 - k^2), the plan's cost model [calc]


def main() -> None:
    cap = json.loads((ROOT / "tests/fixtures/claude_code/capture_bare.jsonl").read_text().splitlines()[0])["body"]
    base = {k: v for k, v in cap.items() if k not in ("messages", "stream")}
    base["max_tokens"] = 512
    script = {"base": base, "max_turns": 4, "gaps_ms": [50, 2000, 50],
              "tool_results": {"Bash": [LS], "Read": [SRC], "Edit": ["The file has been updated."], "*": ["ok"]},
              "cost_model": COST_7B,
              "tasks": [{"name": "list", "user": ["List the files in the current directory.",
                                                  "Which of them are Python files?"]},
                        {"name": "read", "user": ["Read tools/messages_loop.py and say in two sentences what it does.",
                                                  "What does compare() return?"]},
                        {"name": "test", "user": ["Run the tests with python3 -m pytest -q and report the result.",
                                                  "How many tests passed?"],
                         "tool_results": {"Bash": [TESTS], "*": ["ok"]}}]}  # review r1 #3: this task's Bash runs the tests
    OUT.write_text(json.dumps(script, indent=1) + "\n")
    print(f"wrote {OUT.name}: {len(script['tasks'])} tasks")


if __name__ == "__main__":
    main()

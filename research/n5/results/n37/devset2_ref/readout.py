#!/usr/bin/env python3
"""One line per batch of the devset2 reference row, and the tasks whose time went to a tool that waited.

    readout.py WORK_ROOT BATCH.json ...

WORK_ROOT/<batch>/raw_turns.jsonl is the harness's record of the requests. A tool result that says the client's own
limit ended the command ("Command timed out after") is counted per task: two of them are 4 of a task's 6.25 minutes,
so a batch where three or more timeouts, and most of them, carry one is an instrument failure, not a model result (N5 G775)."""
import json
import re
import sys
from pathlib import Path

WAITED = "Command timed out after"
RAN = re.compile(r"hidden tests: (\d+) of (\d+) ran, (\d+) not passed")


def waits(turns: Path) -> dict[str, int]:
    """Per task, the tool results of its last request (the whole conversation) that the client's limit ended."""
    last: dict[str, dict] = {}
    with turns.open() as f:
        for line in f:
            row = json.loads(line)
            last[row["task"]] = row["request"]
    out = {}
    for task, request in last.items():
        blocks = [b for m in request["messages"] if isinstance(m["content"], list) for b in m["content"]]
        out[task] = sum(b.get("type") == "tool_result" and WAITED in json.dumps(b.get("content")) for b in blocks)
    return out


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print(__doc__, file=sys.stderr)
        return 2
    root = Path(argv[1])
    for name in argv[2:]:
        d = json.loads(Path(name).read_text())
        tasks, score = [t for t in d["tasks"] if "skipped" not in t], d["score"]  # a stopped run lists the rest as skipped
        skipped = len(d["tasks"]) - len(tasks)
        ran = {t["name"]: RAN.search(t["why"] or "") for t in tasks}
        none_ran = sorted(n for n, m in ran.items() if m and m[1] == "0")
        failed = sorted(n for n, m in ran.items() if m and m[1] != "0" and not next(t for t in tasks if t["name"] == n)["success"])
        timed = sorted(t["name"] for t in tasks if t["timeout"])
        turns = root / Path(name).stem / "raw_turns.jsonl"
        waited = waits(turns) if turns.is_file() else {}
        print(f"{Path(name).stem}: passed {score['passed']} of {score['tasks']}, timeouts {len(timed)}, tests failed "
              f"{len(failed)}, no test ran {len(none_ran)}, wall {score['wall_s']:.0f} s, turns {score['turns']}, "
              f"peak {d['peak_vram_mib']} MiB" + (f", skipped {skipped}" if skipped else ""))
        print("  passed:", " ".join(sorted(t["name"] for t in tasks if t["success"])) or "-")
        print("  timeouts:", " ".join(f"{n}({waited.get(n, '?')} waits)" for n in timed) or "-")
        print("  no test ran:", " ".join(none_ran) or "-")
        slow = sum(waited.get(n, 0) > 0 for n in timed)
        if slow >= 3 and 2 * slow > len(timed):  # one or two can be a long command of the model's own
            print(f"  INSTRUMENT: {slow} of {len(timed)} timeouts carry a tool that waited for the client's limit")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

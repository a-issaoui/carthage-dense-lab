#!/usr/bin/env python3
"""N5 E38: refuse a queue script that hands one of its own shell functions to `timeout` or to the measuring lock.

  python3 tools/queue_lint.py SCRIPT...

`timeout` and `measuring_lock.py run --` exec their command, so a function defined in the script is not found:
queue 23's sweep (`$L timeout "$(T ...)" bench python3 ...`) failed in 1 s with rc 127 on all four steps and measured
nothing. The wrapper goes outside (`bench $L timeout ... python3 ...`). A queue runs this on itself ($0) at preflight;
exit 1 lists each offending line."""
import re
import sys
from pathlib import Path

FUNC = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*\(\)\s*\{", re.M)
# the command word after `timeout DURATION` (the queues' "$(T ...)" or a literal) and after `$L` (the lock prefix)
AFTER_TIMEOUT = re.compile(r"\btimeout\s+(?:\"\$\(T [^)]*\)\"|\S+)\s+([^\s\"'$-]\S*)")
AFTER_LOCK = re.compile(r"\$L\s+(?!timeout\b)([^\s\"'$-]\S*)")


def problems(text: str) -> list[tuple[int, str]]:
    """[(line number, function name)] for each function handed to timeout or the lock as its command."""
    funcs = set(FUNC.findall(text))
    out: list[tuple[int, str]] = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):  # a continued command (trailing backslash) is one logical line, numbered by its first
        start, cmd = i, lines[i]
        while cmd.endswith("\\") and i + 1 < len(lines):
            i += 1
            cmd = cmd[:-1] + " " + lines[i]
        code = cmd.split(" #", 1)[0] if not cmd.lstrip().startswith("#") else ""
        for rx in (AFTER_TIMEOUT, AFTER_LOCK):
            out += [(start + 1, w) for w in rx.findall(code) if w in funcs]
        i += 1
    return out


def main(argv: list[str]) -> int:
    bad = 0
    for p in argv:
        for n, w in problems(Path(p).read_text()):
            print(f"{p}:{n}: the shell function '{w}' is the command of timeout / the lock (they exec it: rc 127); "
                  f"put the function outside the lock prefix")
            bad += 1
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1:]))

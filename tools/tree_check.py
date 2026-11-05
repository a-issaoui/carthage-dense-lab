#!/usr/bin/env python3
"""N5 E43: is the working tree the commit a queue claims to measure? (research/n5/queue_lib.sh's preflight)

  python3 tools/tree_check.py        exit 0 if clean; exit 1 listing each offending path; exit 2 if git cannot answer

Refused: any changed, staged, deleted or untracked path outside research/*/results/ and reports/ (renames are listed as
their two sides, every untracked file individually), and any ignored source file (.py .cu .cuh .h .cpp .sh) under tests,
tools, native or kernels, which the suite or a step could load while `git status` hides it. Paths are read NUL-delimited
(-z), so spaces, quotes and non-ASCII names are seen whole (Codex E43 lib r1 #2 / #7); a git failure is never a clean
tree (#3)."""
import re
import subprocess
import sys

ALLOWED = re.compile(r"^(research/[^/]+/results/|reports/)")
SOURCE = (".py", ".cu", ".cuh", ".h", ".cpp", ".sh")
LOADED = ("tests/", "tools/", "native/", "kernels/")


def _git(*args: str) -> list[str]:
    r = subprocess.run(["git", *args], capture_output=True)
    if r.returncode:
        raise RuntimeError(f"git {' '.join(args)}: rc {r.returncode}: {r.stderr.decode(errors='replace').strip()[:200]}")
    return [p.decode(errors="surrogateescape") for p in r.stdout.split(b"\0") if p]


def problems() -> list[str]:
    """['changed: PATH' | 'ignored source: PATH'] for every path that makes the tree unlike its commit."""
    out = []
    # porcelain v1 -z: "XY PATH" per entry; --no-renames makes a rename its deletion and its addition
    for entry in _git("status", "--porcelain=v1", "-z", "--no-renames", "--untracked-files=all"):
        path = entry[3:]
        if not ALLOWED.match(path):
            out.append(f"changed: {path}")
    for path in _git("ls-files", "-z", "--others", "--ignored", "--exclude-standard", *LOADED):
        if path.endswith(SOURCE):
            out.append(f"ignored source: {path}")
    return out


def main() -> int:
    try:
        bad = problems()
    except (RuntimeError, OSError) as exc:  # Codex lib r2 #4: no git binary is exit 2 too
        print(f"tree_check: {exc}")
        return 2
    for p in bad:
        print(p)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Pyright with a committed baseline (`make lint`, pre-commit). The 2026-10-27 baseline holds the basic-mode errors
the tree had when the check was added (mostly numpy / torch inference noise, plus imports of modules the historical
tree did not carry over, in frozen MoE / planner / cost-model paths). Any error not in the baseline fails, and so does
a higher count of a baselined one; errors that disappear are reported so the baseline can shrink (`--update`).

An error's key is (file, rule, first line of the message), counted per file: line numbers are left out so that an
edit above an old error does not turn it into a new one.

  python3 tools/pyright_check.py            # exit 1 on any error beyond the baseline
  python3 tools/pyright_check.py --update   # rewrite the baseline to the current errors (review the diff)
"""
import json
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASELINE = ROOT / "tools/pyright_baseline.json"


def current():
    exe = shutil.which("pyright")
    if not exe:
        sys.exit("pyright not found (npm install -g pyright, or pip install pyright)")
    r = subprocess.run([exe, "--outputjson", "-p", str(ROOT / "pyrightconfig.json")],
                       capture_output=True, text=True, cwd=ROOT)
    try:
        out = json.loads(r.stdout)
    except json.JSONDecodeError:
        sys.exit(f"pyright gave no JSON (rc {r.returncode}): {(r.stdout + r.stderr)[-800:]}")
    if r.returncode not in (0, 1):  # 1 = errors found; anything else is a configuration or crash
        sys.exit(f"pyright failed (rc {r.returncode}): {r.stderr[-800:]}")
    errs = Counter()
    where = {}
    for d in out["generalDiagnostics"]:
        if d["severity"] != "error":
            continue
        f = str(Path(d["file"]).resolve().relative_to(ROOT))
        key = (f, d.get("rule", "-"), d["message"].split("\n")[0])
        errs[key] += 1
        where.setdefault(key, []).append(d["range"]["start"]["line"] + 1)
    return errs, where


def load():
    if not BASELINE.exists():
        return Counter()
    return Counter({(e["file"], e["rule"], e["message"]): e["count"] for e in json.loads(BASELINE.read_text())})


def main():
    errs, where = current()
    if sys.argv[1:] == ["--update"]:
        rows = [{"file": f, "rule": r, "message": m, "count": n} for (f, r, m), n in sorted(errs.items())]
        BASELINE.write_text(json.dumps(rows, indent=1) + "\n")
        print(f"baseline: {sum(errs.values())} errors in {len({k[0] for k in errs})} files -> {BASELINE}")
        return
    if sys.argv[1:]:
        sys.exit(__doc__)
    base = load()
    new = {k: n - base[k] for k, n in errs.items() if n > base[k]}
    gone = sum((base - errs).values())
    for (f, r, m), n in sorted(new.items()):
        b = base[(f, r, m)]
        print(f"{f}:{','.join(map(str, where[(f, r, m)]))}: {r}: {m}" + (f" ({b + n} now, {b} baselined)" if b else ""))
    total = sum(errs.values())
    if new:
        print(f"pyright: {sum(new.values())} new error(s) beyond the baseline ({total} total)")
        sys.exit(1)
    print(f"pyright: no new errors ({total} baselined" + (f"; {gone} fixed: run --update to shrink it)" if gone else ")"))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""N5 E24: the gates a change needs, from its diff - gates scaled to what changed, never all of them by habit.

  python3 tools/gate_plan.py BASE [HEAD] [--tier byte_identical|reassociation|precision] [--merge]

BASE is the last validated commit (the one the last queue's preflight stamped); HEAD defaults to HEAD. Everything is
read at HEAD through git (dispatch.json, the tests), so planning another commit does not read the working tree.
Classes (renames count at both ends, deletions at their old path):
  docs    *.md and non-code files under docs/, research/*/results/, research/*/predictions/, reports/, profiles/
  gate    the tools that make the verdicts (release gate, quality, GSM8K, suite runner, lock, stamps): their tests, and
          the gate re-run on the last validated build (its verdict must not change)
  tools   other tools/, scripts/, bench/, research/ code, tests/ and native/test_*: the tests that name the module
  engine  kernels/, native/ (not native/test_*), runtime/, serving/, Makefile: --tier is required, because a diff
          cannot show its own numerics (the tier is the author's claim, its gate the proof)
Tiers (CLAUDE.md, docs/GATES.md): byte_identical = release gate against the newest frozen release (E35) + the touched area's tests; reassociation adds the
long-context NLL and GSM8K set C arms and the speed cells; precision adds the LM NLL A / B and the needle gates.
--merge adds the full suite (CLAUDE.md: once, on the exact tree, before a merge) and EC1 when the server changed.
The register lint runs whenever research/n5/FIXES.md changes; the dispatch tests whenever the engine or
dispatch.json does. An engine file whose diff shows no lines (binary) touches every entry that names it (fail closed).
Exit 2 when an engine change has no --tier."""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TIERS = ("byte_identical", "reassociation", "precision")
CODE = re.compile(r"\.(py|sh|cu|cuh|cpp|c|h|hpp)$")
DOCS = re.compile(r"(\.md$|^docs/|^research/[^/]+/results/|^research/[^/]+/predictions/|^reports/|^profiles/)")
ENGINE = re.compile(r"^(kernels/|native/(?!test_)|runtime/|serving/|Makefile$)")
GATE_TOOLS = {"tools/release_gate.py", "tools/quality.py", "tools/gsm8k_eval.py", "tools/longctx_gate.py",
              "tools/run_suite.py", "tools/measuring_lock.py", "tools/src_stamp.py", "tools/pred_check.py",
              "research/n1/long_nll.py", "research/n1/long_gates.py", "tools/ec1v1_validate.py"}
# N5 E32: EC1 binds the library's loaded-code hash, so any source of build/libcarthage_dense.so or build/carthage-server
# (the Makefile's dependency lists: native/ except the test drivers, kernels/, the Makefile) needs it after a rebuild
LIBRARY = re.compile(r"^(kernels/|native/(?!test_)|Makefile$)")
MIN_ANCHOR = 16  # characters an anchor and a changed line must share (short anchors such as long_rows_ sit everywhere)


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def changed(base, head):
    """Every path the diff touches: both ends of a rename, a deletion at its old path (--no-renames)."""
    rows = git("diff", "--no-renames", "--name-status", f"{base}..{head}").splitlines()
    return sorted({ln.split("\t", 1)[1] for ln in rows if "\t" in ln})


def changed_lines(base, head):
    """{file: [added or removed lines, stripped]} of the diff (a deleted file under its old path)."""
    return parse_diff(git("diff", "--no-renames", "-U0", f"{base}..{head}"))


def parse_diff(text):
    lines, old, f = {}, None, None
    for line in text.splitlines():
        if line.startswith("--- "):
            old = line[6:] if line.startswith("--- a/") else None
        elif line.startswith("+++ "):
            f = line[6:] if line.startswith("+++ b/") else old
        elif f and line[:1] in "+-" and line[1:].strip():
            lines.setdefault(f, []).append(line[1:].strip())
    return lines


def classify(files):
    c = {"docs": [], "gate": [], "tools": [], "engine": []}
    for f in files:
        k = ("gate" if f in GATE_TOOLS else "engine" if ENGINE.search(f)
             else "docs" if DOCS.search(f) and not CODE.search(f) else "tools")
        c[k].append(f)
    return c


def _overlap(a, b, n=MIN_ANCHOR):
    """a and b share a run of at least n characters."""
    short, other = (a, b) if len(a) <= len(b) else (b, a)
    return len(short) >= n and any(short[i:i + n] in other for i in range(len(short) - n + 1))


def newest_release(head="HEAD"):
    """N5 E35: the release a byte_identical change is checked against, the newest frozen one as committed at HEAD
    (reports/release/TAG.json, by its 'frozen' time), so the plan names r2 once r2 exists, not r1 by habit."""
    names = git("ls-tree", "--name-only", f"{head}:reports/release").split()
    frozen = {}
    for n in names:
        if re.fullmatch(r"r\d+\.json", n):
            frozen[n[:-5]] = json.loads(git("show", f"{head}:reports/release/{n}"))["frozen"]
    if not frozen:
        raise ValueError(f"no frozen release committed at {head} (reports/release/rN.json): freeze one first")
    return max(frozen, key=lambda k: frozen[k])


def dispatch_entries(files, lines, head="HEAD"):
    """The dispatch.json entries (read at HEAD) the change touches: their kernel launcher's file (kernels/) changed, a
    changed line shares MIN_ANCHOR characters with one of their anchors, or an anchor's file changed with no readable
    lines (binary: fail closed). A site or host file such as engine_forward.cu holds most entries, so a changed site
    alone does not count."""
    d = json.loads(git("show", f"{head}:research/n5/dispatch.json"))
    blind = {f for f in files if not lines.get(f)}

    def touched(e):
        lf = re.split(r"[\s:,]", str(e.get("launcher", "")))[0]
        if lf in files and (lf.startswith("kernels/") or lf in blind):
            return True
        for a in e.get("anchors", []):
            if a["file"] in blind:
                return True
            if any(_overlap(a["text"], ln) for ln in lines.get(a["file"], [])):
                return True
        return False
    return [e for e in d["entries"] if touched(e)]


def tests_naming(names, head="HEAD"):
    """Tests at HEAD (tests/**/test_*.py, native/test_*) that name any of the names as a word."""
    names = sorted({n for n in names if n and len(n) > 3})
    if not names:
        return []
    pats = [x for n in names for x in ("-e", n)]
    r = subprocess.run(["git", "grep", "-l", "-w", *pats, head, "--", "tests/test_*.py", "tests/**/test_*.py",
                        "native/test_*"], cwd=ROOT, capture_output=True, text=True)
    if r.returncode not in (0, 1):  # 1: no match
        raise RuntimeError(r.stderr)
    return sorted({ln.split(":", 1)[1] for ln in r.stdout.splitlines() if ":" in ln})


def plan(files, tier=None, merge=False, lines=None, head="HEAD"):
    """The gate list for these changed files (lines: changed_lines(), for the touched dispatch entries): [(gate, why)].
    Raises ValueError when an engine change has no tier."""
    c = classify(files)
    gates = [("preflight stamps", "always: the binaries are the ones the sources build (E11)")]
    if "research/n5/FIXES.md" in files:
        gates.append(("pytest tests/test_fixes_register.py", "the register changed"))
    for k in ("gate", "tools"):
        if c[k]:
            mods = {Path(f).stem for f in c[k]}
            tests = sorted(set(tests_naming(mods, head)) | {f for f in c[k] if Path(f).name.startswith("test_")})
            gates.append((f"tests naming the changed {k} files: {' '.join(tests) or '(none found)'}",
                          ", ".join(sorted(mods))))
    if c["gate"]:
        gates.append((f"re-run {' '.join(c['gate'])} on the last validated build", "a verdict tool changed: same verdict"))
    if c["engine"] or "research/n5/dispatch.json" in files:
        gates.append(("pytest tests/test_dispatch_table.py tests/test_dispatch_kernels.py", "dispatch anchors and launches"))
    if c["engine"]:
        if tier not in TIERS:
            raise ValueError(f"engine files changed ({', '.join(c['engine'])}): pass --tier {' | '.join(TIERS)}")
        es = dispatch_entries(c["engine"], lines or {}, head)
        names = {Path(f).stem for f in c["engine"] if f.startswith("kernels/")} | {e["id"] for e in es}
        names |= {re.split(r"[ <(]", str(e.get("launcher", "")).split(" ", 1)[-1])[0] for e in es}
        names |= {re.split(r"[ <(]", str(e.get("kernel", "")))[0] for e in es}
        recorded = sorted({e.get("numerics") for e in es if e.get("numerics")})
        gates.append((f"release gate {newest_release(head)} --sanitize", f"engine, {tier}; touched entries record {recorded or 'none'}"))
        gates.append((f"area tests: {' '.join(tests_naming(names, head)) or '(none found)'}",
                      f"entries {', '.join(sorted(e['id'] for e in es)) or 'none'}"))
        if TIERS.index(tier) >= 1:
            gates.append(("long_nll arms at 16k / 32k, both models (research/n1/long_nll.py)", "reassociation"))
            gates.append(("GSM8K set C, default vs candidate (tools/gsm8k_eval.py)", "reassociation"))
            gates.append(("the frozen speed cells, on vs off (bench/baselines/run.py)", "a numerics change ships only faster"))
        if TIERS.index(tier) >= 2:
            gates.append(("LM NLL A / B (tools/quality.py) and the needle gates (research/n1/long_gates.py)", "precision"))
    if merge:
        gates.append(("full suite (tools/run_suite.py)", "before a merge, on the exact tree"))
        if any(LIBRARY.search(f) for f in files):
            gates.append(("EC1 v1 (tools/ec1v1_validate.py)", "the library or the server was rebuilt"))
    return gates


def main(argv=None):
    ap = argparse.ArgumentParser(description="the gates a change needs, from its diff (N5 E24)")
    ap.add_argument("base")
    ap.add_argument("head", nargs="?", default="HEAD")
    ap.add_argument("--tier", choices=TIERS)
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args(argv)
    files = changed(a.base, a.head)
    try:
        gates = plan(files, a.tier, a.merge, changed_lines(a.base, a.head), a.head)
    except ValueError as e:
        print(f"gate_plan: {e}", file=sys.stderr)
        return 2
    print(f"{len(files)} files changed {a.base}..{a.head}")
    for g, why in gates:
        print(f"- {g}   [{why}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())

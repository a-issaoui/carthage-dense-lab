"""Probe Claude Code's own permission matcher with the fake engine: one session per call, the tool result of the
second request says whether the call ran or was denied. Usage: probe_perm.py E2E1_PY OUT.json"""
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

spec = importlib.util.spec_from_file_location("e2e1", sys.argv[1])
e2e1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e2e1)

CMDS = ["git log --oneline", "git show HEAD", "git show HEAD:calc.py", "git diff HEAD", "git status", "git blame calc.py",
        "git rev-parse HEAD", "git -C /tmp/w log --oneline", "git -C /tmp/w show HEAD:calc.py", "git -C /tmp/w diff",
        "git -C /tmp/w status", "git -C /tmp/w blame calc.py", "git -C /tmp/w rev-parse HEAD", "git -C . log",
        "git -C /tmp/w status --porcelain", "git -C /tmp/w log --oneline -3",
        "git commit --allow-empty -m x", "git -C /tmp/w commit --allow-empty -m x", "git reset --hard",
        "git -C /tmp/w checkout -- calc.py", "git config user.name x", "git log --output=o.txt",
        "git diff --output=o.txt", "git -C /tmp/w log --output=o.txt", "git -C /tmp/w diff --output=o.txt",
        "git -C . show --output=o.txt HEAD", "git -C /tmp/w log -p --ext-diff", "git -C /tmp/w log && rm -f calc.py",
        "git stash", "git -C /tmp/w tag t1", "git -C /etc log", "git -c core.pager=x log",
        "git -C /tmp/w commit --allow-empty -m log:"]
CALLS = [("Bash", {"command": c}) for c in CMDS] + [
    ("Edit", {"file_path": "/tmp/w/probe_new.py", "old_string": "", "new_string": "print({'a': 1})\n"})]
if len(sys.argv) > 3:
    CALLS = [c for c in CALLS if sys.argv[3] in json.dumps(c)]
out = {}
for name, args in CALLS:
    text = f"<tool_call>\n{json.dumps({'name': name, 'arguments': args})}\n</tool_call>\n"
    work = Path(tempfile.mkdtemp(prefix="perm-", dir="/var/tmp/carthage-e2e/stack"))
    repo = work / "repo"
    e2e1.make_repo(repo, {"calc.py": "x = 1\n"})
    variant = e2e1.parse_variant("run,short,terse")
    with e2e1.stack("fake", work, text, e2e1.find_claude()) as st:
        row = st.session("p", "Go.", repo, st.env(work / "home", variant), 12.0, None, variant, scored=False)
    res = [r for t in row["turns"] for r in t.get("request", {}).get("tool_results", [])]
    first = res[0] if res else {}
    content = str(first.get("content"))
    denied = "approval" in content or "permission" in content.lower()
    key = args.get("command") or f"{name} {args['file_path']}"
    out[key] = {"denied": denied, "is_error": first.get("is_error"), "content": content[:200],
                "o_txt_written": (repo / "o.txt").exists(), "new_file": (repo / "probe_new.py").exists(),
                "commits": len(e2e1.subprocess.run(["git", "log", "--oneline"], cwd=repo, capture_output=True,
                                                   text=True).stdout.splitlines())}
    print(("DENIED " if denied else "ran    ") + key, "|", content[:90].replace("\n", " "), "|",
          {k: v for k, v in out[key].items() if k in ("o_txt_written", "new_file", "commits")}, flush=True)
    e2e1.shutil.rmtree(work, ignore_errors=True)
Path(sys.argv[2]).write_text(json.dumps(out, indent=1) + "\n")

"""Score the kept trees of timed-out E2E-2 tasks with the harness's own check_hidden (on a copy)."""
import json, shutil, sys, tempfile
from pathlib import Path
sys.path.insert(0, "research/n5/results/claude_backend/e2e1")
import e2e1
tasks = e2e1.e2e2_tasks().TASKS
tasks = {t["name"]: t for t in tasks} if isinstance(tasks, list) else tasks
out = []
for r in (1, 2, 3):
    row = json.load(open(f"research/n5/results/n37/combined/e2e2_combined_r{r}.json"))
    for t in row["tasks"]:
        if not t["timeout"]:
            continue
        src = Path(f"<scratch>/combined/e2e2_combined_r{r}/repo_{t['name']}")
        with tempfile.TemporaryDirectory(dir="/var/tmp") as d:
            repo = Path(d) / src.name
            shutil.copytree(src, repo, symlinks=True)
            ok, why = e2e1.check_hidden(tasks[t["name"]], repo)
        out.append({"row": r, "task": t["name"], "tree_passes": ok, "why": why})
        print(out[-1], flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
